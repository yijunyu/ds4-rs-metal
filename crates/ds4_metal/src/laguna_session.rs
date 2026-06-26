//! Laguna S 2.1 decode session — the optimized (tile-rs) engine for the `laguna`
//! GGUF architecture. Mirrors the `GlmDecodeRunner`/`GlmDecodeSession` shape
//! (open → new → prefill → step/logits/pos) so `ds4_server` drives it through the
//! same generation loop.
//!
//! Arch (verified vs the real gguf header, see `ds4_engine::gguf::LagunaConfig`):
//! GQA attention with a PER-LAYER head count [48,72,…], head_dim 128, 8 KV heads,
//! NeoX/YaRN partial-RoPE (n_rot 64), SWA-512 on some layers; a leading dense FFN
//! block (layer 0, Q8_0) then routed MoE (Q2_K layers 1-20, Q3_K layers 21-47) +
//! a Q8_0 shared expert; all non-routed weights Q8_0.
//!
//! WIP: the heavy matmuls run on the lifted+gated Laguna GPU kernels (dispatched
//! directly here, reading back between ops for correctness-first); cheap glue
//! (full-hidden RMSNorm, SiLU, residual, router top-k) runs on the CPU. Decode
//! coherence is validated separately; this file's bar is "compiles + other engines
//! unaffected".

#![cfg(target_os = "macos")]

use std::path::Path;

use anyhow::{anyhow, Result};
use metal::{Buffer, MTLResourceOptions, MTLSize};

use ds4_engine::gguf::{GgmlType, LagunaConfig};
use ds4_engine::glm5_stream::ShardedGguf;

use crate::MetalDispatcher;

const HEAD_DIM: usize = 128;
const QK8: usize = 32;
const BLK_Q8_0: usize = 34; // half d + int8 qs[32]

/// f32 → IEEE-754 binary16 bits (round-to-nearest-even), for the f16 KV cache.
fn f32_to_f16(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let mut exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let mant = b & 0x7f_ffff;
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        let mant = mant | 0x80_0000;
        let shift = 14 - exp;
        let mut m = mant >> shift;
        if (mant >> (shift - 1)) & 1 == 1 {
            m += 1;
        }
        return sign | m as u16;
    } else if exp >= 0x1f {
        return sign | 0x7c00;
    }
    let mut m = (mant >> 13) as u16;
    if (mant >> 12) & 1 == 1 {
        m += 1;
        if m == 0x400 {
            m = 0;
            exp += 1;
        }
    }
    sign | ((exp as u16) << 10) | m
}

/// Long-lived Laguna model handle: weights + config + Metal dispatcher.
pub struct LagunaDecodeRunner {
    cfg: LagunaConfig,
    g: ShardedGguf,
    d: MetalDispatcher,
    cap: usize,
}

impl LagunaDecodeRunner {
    pub fn open(path: &Path, ctx: u32) -> Result<Self> {
        let g = ShardedGguf::open(path)?;
        let cfg = LagunaConfig::from_gguf(g.meta_gguf())?;
        let d = MetalDispatcher::new()?;
        Ok(Self {
            cfg,
            g,
            d,
            cap: ctx.max(1) as usize,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.cfg.vocab_size as usize
    }
}

/// GQA KV ring — per-layer CPU f32 k/v rows (`n_head_kv*head_dim`), appended per
/// step. Uploaded to a f16 Metal buffer for the attention kernel each call.
struct LagunaKvCache {
    k: Vec<Vec<f32>>, // [layer][pos * kv_width + c]
    v: Vec<Vec<f32>>,
    n_pos: usize,
}

impl LagunaKvCache {
    fn new(n_layers: usize) -> Self {
        Self {
            k: vec![Vec::new(); n_layers],
            v: vec![Vec::new(); n_layers],
            n_pos: 0,
        }
    }
}

/// Small GPU "glue" kernels (RMSNorm / vec-add / silu-mul / kv-store), compiled
/// once from an inline MSL library so the per-layer forward can keep the residual
/// hidden state GPU-RESIDENT and chain dispatches without host round-trips.
const GLUE_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;
// out = (x / rms(x)) * w   (full-hidden RMSNorm × learned weight)
kernel void lag_rms_norm_mul(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* out     [[buffer(2)]],
    constant uint& n      [[buffer(3)]],
    constant float& eps   [[buffer(4)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tcount [[threads_per_threadgroup]]) {
    threadgroup float sh[1024];
    float acc = 0.0f;
    for (uint i = tid; i < n; i += tcount) { float v = x[i]; acc += v * v; }
    sh[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tcount >> 1; s != 0u; s >>= 1) {
        if (tid < s) sh[tid] += sh[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv = rsqrt(sh[0] / (float)n + eps);
    for (uint i = tid; i < n; i += tcount) out[i] = x[i] * inv * w[i];
}
// a += b
kernel void lag_vec_add(
    device float* a       [[buffer(0)]],
    device const float* b [[buffer(1)]],
    constant uint& n      [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid < n) a[gid] += b[gid];
}
// out = silu(gate) * up
kernel void lag_silu_mul(
    device const float* gate [[buffer(0)]],
    device const float* up   [[buffer(1)]],
    device float* out        [[buffer(2)]],
    constant uint& n         [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid < n) { float g = gate[gid]; out[gid] = (g / (1.0f + exp(-g))) * up[gid]; }
}
// FUSED residual pair: a += b; a += c, in one dispatch.
//
// The glue block is not doing work, it is paying a dispatch floor. Measured on
// Laguna XS 2.1: lag_vec_add moves 24 KB in 9.9 us = 2.5 GB/s against ~800 GB/s
// of peak bandwidth, i.e. ~300x below the hardware -- the time is launch
// overhead, not memory. 430 glue dispatches per token at a ~10-20 us floor is
// ~6.7 ms of a 25 ms budget, so the only lever here is FEWER DISPATCHES.
//
// Bit-identical to the two sequential adds it replaces: the accumulation order
// (a + b) + c is preserved exactly, so this is not an approximation.
kernel void lag_vec_add2(
    device float* a       [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device const float* c [[buffer(2)]],
    constant uint& n      [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid < n) a[gid] = (a[gid] + b[gid]) + c[gid];
}
// FUSED residual + RMSNorm: x += add, then out = rmsnorm(x) * w.
//
// Same motivation. Safe to fuse because lag_rms_norm_mul is already a SINGLE
// threadgroup (it reduces over the whole row in threadgroup memory), so the add
// costs nothing extra in parallelism -- it just moves into the threadgroup that
// was going to read x anyway, behind one barrier. Bit-identical: the add is the
// same add, and the reduction below is byte-for-byte the lag_rms_norm_mul body.
kernel void lag_add_rms_norm_mul(
    device float* x         [[buffer(0)]],
    device const float* add [[buffer(1)]],
    device const float* w   [[buffer(2)]],
    device float* out       [[buffer(3)]],
    constant uint& n        [[buffer(4)]],
    constant float& eps     [[buffer(5)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tcount [[threads_per_threadgroup]]) {
    threadgroup float sh[1024];
    for (uint i = tid; i < n; i += tcount) x[i] += add[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float acc = 0.0f;
    for (uint i = tid; i < n; i += tcount) { float v = x[i]; acc += v * v; }
    sh[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tcount >> 1; s != 0u; s >>= 1) {
        if (tid < s) sh[tid] += sh[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv = rsqrt(sh[0] / (float)n + eps);
    for (uint i = tid; i < n; i += tcount) out[i] = x[i] * inv * w[i];
}
// Router logits: out[e] = sum_i w[e*in + i] * x[i]  (f32 weight, one SIMDGROUP per
// expert). 32 lanes stride the reduction, simd_sum combines — coalesced reads + high
// occupancy (out_dim simdgroups) vs the old one-thread-per-expert (out_dim threads,
// latency-bound). Dispatch: out_dim threadgroups × 32 threads.
kernel void lag_f32_matvec(
    device const float* w   [[buffer(0)]],
    device const float* x   [[buffer(1)]],
    device float* out       [[buffer(2)]],
    constant uint& in_dim   [[buffer(3)]],
    constant uint& out_dim  [[buffer(4)]],
    uint e    [[threadgroup_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]]) {
    if (e >= out_dim) return;
    device const float* wr = w + (uint64_t)e * in_dim;
    float s = 0.0f;
    for (uint i = lane; i < in_dim; i += 32u) s += wr[i] * x[i];
    s = simd_sum(s);
    if (lane == 0) out[e] = s;
}
// FUSED router: logits + top-k in ONE dispatch.
//
// The split version costs two launches per MoE layer, and the top-k half is a
// SINGLE threadgroup whose ~43 us is almost entirely launch latency rather than
// work (it reduces 256 values). Fusing removes one launch per layer -- 39 of
// them per token on Laguna XS.
//
// MEASURED NO-GO ON M1 ULTRA -- KEPT SO IT IS NOT RE-TRIED. The trade is that
// the split matvec runs 256 threadgroups across the whole GPU while the fused
// kernel must stay in ONE (top-k needs a threadgroup-wide reduction over every
// expert), so the matvec loses its spread. That loss dwarfs the saved launch:
// interleaved on Laguna XS 2.1, three paired rounds, decode tok/s
//   split  51.65  51.89  49.80
//   fused  18.99  18.49  18.68
// i.e. 2.7x SLOWER. The router's ~3.4 ms/token is launch-latency-bound and the
// split pair is already near that floor; a fused kernel cannot beat it without
// device-wide sync, which Metal does not offer inside a dispatch. Default OFF.
//
// Bit-exactness: the per-expert reduction keeps the SAME 32-lane stride and
// simd_sum as lag_f32_matvec, so the logits are identical float-for-float and
// the top-k that follows is the same code on the same inputs.
kernel void lag_router_fused(
    device const float* w      [[buffer(0)]],
    device const float* x      [[buffer(1)]],
    device const float* bias   [[buffer(2)]],
    device int* selected       [[buffer(3)]],
    device float* weights      [[buffer(4)]],
    constant uint& in_dim      [[buffer(5)]],
    constant uint& n_expert    [[buffer(6)]],
    constant uint& top_k       [[buffer(7)]],
    constant float& scale      [[buffer(8)]],
    constant uint& norm        [[buffer(9)]],
    uint tid       [[thread_position_in_threadgroup]],
    uint tcount    [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]) {
    threadgroup float lg[256];   // logits
    threadgroup float sc[256];   // score = p + bias   (taken -> -INF)
    threadgroup float pp[256];   // pre-bias sigmoid p
    threadgroup float rv[256];   // reduction scratch (value)
    threadgroup int   ri[256];   // reduction scratch (index)
    threadgroup float psum;

    // logits. One SIMDGROUP per expert, strided over experts so each
    // simdgroup handles n_expert / n_simdgroups of them.
    const uint n_simd = tcount / 32u;
    for (uint e = simd_id; e < n_expert; e += n_simd) {
        device const float* wr = w + (uint64_t)e * in_dim;
        float acc = 0.0f;
        for (uint i = simd_lane; i < in_dim; i += 32u) acc += wr[i] * x[i];
        acc = simd_sum(acc);
        if (simd_lane == 0) lg[e] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // identical to lag_router_topk, reading lg[] instead of global.
    for (uint e = tid; e < n_expert; e += tcount) {
        float p = 1.0f / (1.0f + exp(-lg[e]));
        pp[e] = p;
        sc[e] = p + bias[e];
    }
    if (tid == 0) psum = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 0; s < top_k; s++) {
        float myv = -INFINITY; int myi = -1;
        for (uint e = tid; e < n_expert; e += tcount) {
            if (sc[e] > myv) { myv = sc[e]; myi = (int)e; }
        }
        rv[tid] = myv; ri[tid] = myi;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint wdt = tcount >> 1; wdt != 0u; wdt >>= 1) {
            if (tid < wdt && rv[tid + wdt] > rv[tid]) { rv[tid] = rv[tid + wdt]; ri[tid] = ri[tid + wdt]; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0) {
            int best = ri[0];
            selected[s] = best;
            weights[s] = pp[best];
            psum += pp[best];
            sc[best] = -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        float inv = (norm != 0u && psum > 0.0f) ? (1.0f / psum) : 1.0f;
        for (uint s = 0; s < top_k; s++) weights[s] = weights[s] * inv * scale;
    }
}
// Router top-k: replicates the coherent CPU router. sigmoid(logit)→p; score=p+bias;
// pick top_k by score; weight = (pre-bias p, normalized over selected)*scale. One
// threadgroup of `tcount` (power-of-two, ≥ n_expert) threads: parallel sigmoid/score
// then top_k rounds of parallel tree-argmax. Tie-break keeps the LOWEST index (strict
// >), matching the old serial scan; the selection-order psum + normalization stay on
// tid 0 → bit-identical to the serial version for identical logits.
kernel void lag_router_topk(
    device const float* logits [[buffer(0)]],
    device const float* bias   [[buffer(1)]],
    device int* selected       [[buffer(2)]],
    device float* weights      [[buffer(3)]],
    constant uint& n_expert    [[buffer(4)]],
    constant uint& top_k       [[buffer(5)]],
    constant float& scale      [[buffer(6)]],
    constant uint& norm        [[buffer(7)]],
    uint tid    [[thread_position_in_threadgroup]],
    uint tcount [[threads_per_threadgroup]]) {
    threadgroup float sc[256];   // score = p + bias   (taken → -INF)
    threadgroup float pp[256];   // pre-bias sigmoid p
    threadgroup float rv[256];   // reduction scratch (value)
    threadgroup int   ri[256];   // reduction scratch (index)
    threadgroup float psum;
    for (uint e = tid; e < n_expert; e += tcount) {
        float p = 1.0f / (1.0f + exp(-logits[e]));
        pp[e] = p;
        sc[e] = p + bias[e];
    }
    if (tid == 0) psum = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 0; s < top_k; s++) {
        // Each thread's local argmax over its strided experts (lowest index on ties).
        float myv = -INFINITY; int myi = -1;
        for (uint e = tid; e < n_expert; e += tcount) {
            if (sc[e] > myv) { myv = sc[e]; myi = (int)e; }
        }
        rv[tid] = myv; ri[tid] = myi;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint w = tcount >> 1; w != 0u; w >>= 1) {
            if (tid < w && rv[tid + w] > rv[tid]) { rv[tid] = rv[tid + w]; ri[tid] = ri[tid + w]; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0) {
            int best = ri[0];
            selected[s] = best;
            weights[s] = pp[best];  // pre-bias p; normalized below
            psum += pp[best];
            sc[best] = -INFINITY;   // mark taken
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        float inv = (norm != 0u && psum > 0.0f) ? (1.0f / psum) : 1.0f;
        for (uint s = 0; s < top_k; s++) weights[s] = weights[s] * inv * scale;
    }
}
// Store one position's k,v (f32) into the f16 ring at row (pos % cap).
kernel void lag_kv_store(
    device const float* k [[buffer(0)]],
    device const float* v [[buffer(1)]],
    device half* kring    [[buffer(2)]],
    device half* vring    [[buffer(3)]],
    constant uint& row    [[buffer(4)]],
    constant uint& width  [[buffer(5)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid < width) {
        uint dst = row * width + gid;
        kring[dst] = (half)k[gid];
        vring[dst] = (half)v[gid];
    }
}
"#;

struct Glue {
    rms_norm_mul: metal::ComputePipelineState,
    vec_add: metal::ComputePipelineState,
    silu_mul: metal::ComputePipelineState,
    kv_store: metal::ComputePipelineState,
    f32_matvec: metal::ComputePipelineState,
    router_topk: metal::ComputePipelineState,
    router_fused: metal::ComputePipelineState,
    vec_add2: metal::ComputePipelineState,
    add_rms_norm: metal::ComputePipelineState,
}

impl Glue {
    fn build(dev: &metal::Device) -> Result<Self> {
        let lib = dev
            .new_library_with_source(GLUE_MSL, &metal::CompileOptions::new())
            .map_err(|e| anyhow!("laguna glue lib compile: {e}"))?;
        let p = |name: &str| -> Result<metal::ComputePipelineState> {
            let f = lib
                .get_function(name, None)
                .map_err(|e| anyhow!("glue fn {name}: {e}"))?;
            dev.new_compute_pipeline_state_with_function(&f)
                .map_err(|e| anyhow!("glue pso {name}: {e}"))
        };
        Ok(Self {
            rms_norm_mul: p("lag_rms_norm_mul")?,
            vec_add: p("lag_vec_add")?,
            silu_mul: p("lag_silu_mul")?,
            kv_store: p("lag_kv_store")?,
            f32_matvec: p("lag_f32_matvec")?,
            router_topk: p("lag_router_topk")?,
            router_fused: p("lag_router_fused")?,
            vec_add2: p("lag_vec_add2")?,
            add_rms_norm: p("lag_add_rms_norm_mul")?,
        })
    }
}

pub struct LagunaDecodeSession<'r> {
    r: &'r LagunaDecodeRunner,
    logits: Vec<f32>,
    /// GPU glue pipelines (RMSNorm/vec-add/silu/kv-store), built lazily.
    glue: Option<Glue>,
    /// Persistent per-layer f16 KV rings [cap × kv_width], written by lag_kv_store,
    /// read directly by the GQA attention kernel (ring index = pos % cap).
    kring: Vec<Buffer>,
    vring: Vec<Buffer>,
    /// Cached f32 norm-weight buffers (attn_norm, ffn_norm, q_norm, k_norm per layer;
    /// output_norm), so they upload once, not per token.
    norm_bufs: std::collections::HashMap<String, Buffer>,
    cap: usize,
    n_pos: usize,
}

impl<'r> LagunaDecodeSession<'r> {
    pub fn new(r: &'r LagunaDecodeRunner) -> Self {
        Self {
            r,
            logits: Vec::new(),
            glue: None,
            kring: Vec::new(),
            vring: Vec::new(),
            norm_bufs: std::collections::HashMap::new(),
            cap: r.cap,
            n_pos: 0,
        }
    }

    /// Lazily build glue pipelines + per-layer KV rings (needs the device + dims).
    fn ensure_gpu(&mut self) -> Result<()> {
        if self.glue.is_some() {
            return Ok(());
        }
        let dev = self.r.d.metal_device();
        self.glue = Some(Glue::build(dev)?);
        let n_layers = self.r.cfg.n_layers as usize;
        let kv_width = self.r.cfg.n_head_kv as usize * HEAD_DIM;
        let ring_elems = self.cap * kv_width;
        for _ in 0..n_layers {
            // f16 ring: 2 bytes/elem, zero-initialized.
            self.kring.push(dev.new_buffer(
                (ring_elems * 2) as u64,
                MTLResourceOptions::StorageModeShared,
            ));
            self.vring.push(dev.new_buffer(
                (ring_elems * 2) as u64,
                MTLResourceOptions::StorageModeShared,
            ));
        }
        Ok(())
    }

    pub fn prefill(&mut self, prompt_tokens: &[i32]) -> Result<()> {
        for &t in prompt_tokens {
            self.logits = self.decode_step(t as usize)?;
        }
        Ok(())
    }

    pub fn step(&mut self, token: i32) -> Result<()> {
        self.logits = self.decode_step(token as usize)?;
        Ok(())
    }

    pub fn logits(&self) -> &[f32] {
        &self.logits
    }

    pub fn pos(&self) -> u32 {
        self.n_pos as u32
    }

    /// Microbench each decode kernel category (N dispatches/cb → per-dispatch GPU
    /// time, cb overhead amortized) × per-token count → ranked per-token breakdown.
    pub fn profile(&mut self) -> Result<()> {
        self.ensure_gpu()?;
        let r = self.r;
        let cfg = r.cfg.clone();
        let d = &r.d;
        let dev = d.metal_device();
        let queue = d.laguna_queue();
        let glue = self.glue.as_ref().unwrap();
        let hidden = cfg.d_model as usize;
        let expert_ff = cfg.expert_ff as usize;
        let n_used = cfg.n_expert_used as usize;
        let mv = MvSet::build(d)?;
        let iters = 40usize;

        let mk = |bytes: usize| dev.new_buffer(bytes as u64, MTLResourceOptions::StorageModeShared);
        // Time `iters` dispatches of `f` in one cb; return per-dispatch ms.
        let bench = |f: &dyn Fn(&metal::ComputeCommandEncoderRef)| -> f64 {
            // warmup
            let wcb = queue.new_command_buffer();
            let we = wcb.new_compute_command_encoder();
            f(we);
            we.end_encoding();
            wcb.commit();
            wcb.wait_until_completed();
            let t0 = std::time::Instant::now();
            let cb = queue.new_command_buffer();
            let e = cb.new_compute_command_encoder();
            for _ in 0..iters {
                f(e);
            }
            e.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            t0.elapsed().as_secs_f64() * 1000.0 / iters as f64
        };

        let q8 = |in_d: usize, out_d: usize| -> (QWeight, Buffer, Buffer, usize, usize) {
            let w = QWeight {
                buf: mk(out_d * (in_d / QK8) * BLK_Q8_0),
                tt: GgmlType::Q8_0,
            };
            let x = out_f32(dev, in_d);
            let o = out_f32(dev, out_d);
            (w, x, o, in_d, out_d)
        };
        let q8_bench = |in_d: usize, out_d: usize| -> f64 {
            let (w, x, o, id, od) = q8(in_d, out_d);
            // Synthetic buffers of the right SIZE; the dispatch is what is being
            // timed, so a select() failure here would be a harness bug, not data.
            bench(&|e| {
                let _ = enc_matvec(e, &mv, &w, &x, &o, id, od);
            })
        };

        // Routed MoE (Q2_K / Q3_K) pair-swiglu + down. Small n_total (16) — GPU time
        // depends on n_used selected, not n_total.
        let n_total = 16usize;
        let sel: Vec<i32> = (0..n_used as i32).collect();
        let sel_buf = dev.new_buffer_with_data(
            sel.as_ptr() as *const _,
            (n_used * 4) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let wts = out_f32(dev, n_used);
        let xf = out_f32(dev, hidden);
        let moe_bench = |gt: GgmlType, pair: bool| -> f64 {
            let bs = gt.block_size();
            let ts = gt.type_size();
            let name = routed_pipeline_name(gt, pair).unwrap();
            let pso = d.laguna_pipeline(name).unwrap();
            let rows_per_tg: u64 = if gt == GgmlType::Q2_K { 8 } else { 4 };
            let mid = out_f32(dev, n_used * expert_ff);
            if pair {
                let gate_row_bytes = (hidden / bs * ts) as u64;
                let gate_expert_bytes = ((expert_ff * hidden) / bs * ts) as u64;
                let gbuf = mk(n_total * (expert_ff * hidden / bs) * ts);
                let ubuf = mk(n_total * (expert_ff * hidden / bs) * ts);
                let args = GlmRoutedMoeArgs {
                    in_dim: hidden as u32,
                    mid_dim: expert_ff as u32,
                    out_dim: 0,
                    n_total_expert: n_total as u32,
                    n_expert_used: n_used as u32,
                    n_tokens: 1,
                    mid_token_stride: (n_used * expert_ff) as u32,
                    down_type: 0,
                    tp_rank: 0,
                    tp_world: 0,
                    tp_expert_base: 0,
                    gate_expert_bytes,
                    gate_row_bytes,
                    up_expert_bytes: gate_expert_bytes,
                    up_row_bytes: gate_row_bytes,
                    down_expert_bytes: 0,
                    down_row_bytes: 0,
                };
                bench(&|e| {
                    e.set_compute_pipeline_state(&pso);
                    e.set_buffer(0, Some(&gbuf), 0);
                    e.set_buffer(1, Some(&ubuf), 0);
                    e.set_buffer(2, Some(&xf), 0);
                    e.set_buffer(3, Some(&sel_buf), 0);
                    e.set_buffer(4, Some(&wts), 0);
                    e.set_buffer(5, Some(&mid), 0);
                    e.set_bytes(
                        6,
                        std::mem::size_of::<GlmRoutedMoeArgs>() as u64,
                        &args as *const _ as *const _,
                    );
                    e.dispatch_thread_groups(
                        MTLSize {
                            width: (expert_ff as u64 + rows_per_tg - 1) / rows_per_tg,
                            height: n_used as u64,
                            depth: 1,
                        },
                        MTLSize {
                            width: 64,
                            height: 1,
                            depth: 1,
                        },
                    );
                })
            } else {
                let down_row_bytes = (expert_ff / bs * ts) as u64;
                let down_expert_bytes = ((hidden * expert_ff) / bs * ts) as u64;
                let dbuf = mk(n_total * (hidden * expert_ff / bs) * ts);
                let out = out_f32(dev, hidden);
                let args = GlmRoutedMoeArgs {
                    in_dim: 0,
                    mid_dim: expert_ff as u32,
                    out_dim: hidden as u32,
                    n_total_expert: n_total as u32,
                    n_expert_used: n_used as u32,
                    n_tokens: 1,
                    mid_token_stride: (n_used * expert_ff) as u32,
                    down_type: 0,
                    tp_rank: 0,
                    tp_world: 0,
                    tp_expert_base: 0,
                    gate_expert_bytes: 0,
                    gate_row_bytes: 0,
                    up_expert_bytes: 0,
                    up_row_bytes: 0,
                    down_expert_bytes,
                    down_row_bytes,
                };
                bench(&|e| {
                    e.set_compute_pipeline_state(&pso);
                    e.set_buffer(0, Some(&dbuf), 0);
                    e.set_buffer(1, Some(&sel_buf), 0);
                    e.set_buffer(2, Some(&mid), 0);
                    e.set_buffer(3, Some(&out), 0);
                    e.set_bytes(
                        4,
                        std::mem::size_of::<GlmRoutedMoeArgs>() as u64,
                        &args as *const _ as *const _,
                    );
                    e.dispatch_thread_groups(
                        MTLSize {
                            width: (hidden as u64 + rows_per_tg - 1) / rows_per_tg,
                            height: 1,
                            depth: 1,
                        },
                        MTLSize {
                            width: 64,
                            height: 1,
                            depth: 1,
                        },
                    );
                })
            }
        };

        // (label, per-dispatch ms, per-token count)
        //
        // DIMENSIONS AND COUNTS COME FROM cfg, not from literals. They used to be
        // hardcoded to Laguna S 2.1 (3072->6144, 72 heads, 47 MoE layers), so
        // profiling ANY other Laguna -- XS 2.1 is 2048->8192 with 40 layers --
        // silently reported S's cost model under the other model's name. A
        // profile that does not describe the model you ran is worse than none.
        let n_layers = cfg.n_layers as usize;
        let n_moe = n_layers.saturating_sub(cfg.leading_dense as usize);
        // The routed-expert quant, READ FROM THE FILE. Hardcoding a Q2_K/Q3_K
        // split reported Laguna S's mix for a model whose experts are uniformly
        // Q4_K, inventing two rows that do not exist and omitting the one that
        // does.
        let moe_quant = r
            .g
            .raw_handle(&wname(cfg.leading_dense as usize, "ffn_gate_exps"))
            .map(|(_, t, _)| t)
            .unwrap_or(GgmlType::Q4_K);
        // Widest per-layer q projection: Laguna's head count varies by layer
        // (XS alternates 48/64, S 48/72), and the widest is what the kernel is
        // sized for.
        let q_dim = cfg.head_count.iter().copied().max().unwrap_or(0) as usize * HEAD_DIM;
        let vocab = cfg.vocab_size as usize;
        let kv_dim = cfg.n_head_kv as usize * HEAD_DIM;
        let sff = cfg.shared_ff as usize;
        let mut rows: Vec<(String, f64, usize)> = Vec::new();
        rows.push((
            format!("q8_0 attn_q ({hidden}->{q_dim})"),
            q8_bench(hidden, q_dim),
            n_layers,
        ));
        rows.push((
            format!("q8_0 attn_o ({q_dim}->{hidden})"),
            q8_bench(q_dim, hidden),
            n_layers,
        ));
        rows.push((
            format!("q8_0 attn_kv ({hidden}->{kv_dim})"),
            q8_bench(hidden, kv_dim),
            n_layers * 2,
        ));
        rows.push((
            format!("q8_0 shexp g/u ({hidden}->{sff})"),
            q8_bench(hidden, sff),
            n_moe * 2,
        ));
        rows.push((
            format!("q8_0 shexp down ({sff}->{hidden})"),
            q8_bench(sff, hidden),
            n_moe,
        ));
        rows.push((
            format!("q8_0 lm_head ({hidden}->{vocab})"),
            q8_bench(hidden, vocab),
            1,
        ));
        rows.push((
            format!("{:?} pair-swiglu", moe_quant),
            moe_bench(moe_quant, true),
            n_moe,
        ));
        rows.push((
            format!("{moe_quant:?} down"),
            moe_bench(moe_quant, false),
            n_moe,
        ));

        // --- Glue kernels (rope / gqa / rms_norm / vec_add / silu / router / kv_store). ---
        let hbuf = out_f32(dev, hidden);
        let wnorm = out_f32(dev, hidden);
        let xn = out_f32(dev, hidden);
        rows.push((
            format!("glue rms_norm ({hidden})"),
            bench(&|e| enc_rms_norm(e, &glue.rms_norm_mul, &hbuf, &wnorm, &xn, hidden)),
            n_layers * 2,
        ));
        rows.push((
            format!("glue vec_add ({hidden})"),
            bench(&|e| enc_vec_add(e, &glue.vec_add, &hbuf, &xn, hidden)),
            n_layers * 3 + 30,
        ));
        let g1 = out_f32(dev, expert_ff);
        rows.push((
            format!("glue silu_mul ({expert_ff})"),
            bench(&|e| enc_silu_mul(e, &glue.silu_mul, &g1, &g1, &g1, expert_ff)),
            n_layers,
        ));
        // Router: f32 matvec (3072->n_expert) then single-tg top-k.
        let ne = cfg.n_expert as usize;
        let rlog = out_f32(dev, ne);
        let rw = out_f32(dev, ne * hidden);
        let rb = out_f32(dev, ne);
        let selb = dev.new_buffer((n_used * 4) as u64, MTLResourceOptions::StorageModeShared);
        rows.push((
            format!("router f32_matvec ({hidden}->{ne})"),
            bench(&|e| enc_f32_matvec(e, &glue.f32_matvec, &rw, &hbuf, &rlog, hidden, ne)),
            n_moe,
        ));
        rows.push((
            format!("router top-k ({ne})"),
            bench(&|e| {
                enc_router_topk(
                    e,
                    &glue.router_topk,
                    &rlog,
                    &rb,
                    &selb,
                    &wts,
                    ne,
                    n_used,
                    2.5,
                    true,
                )
            }),
            n_moe,
        ));
        // rope + gqa (widest-head layer, key_count ~ small at decode).
        let rope_pso = d.laguna_pipeline("laguna_head_rms_norm_rope_neox").unwrap();
        let gqa_pso = d
            .laguna_pipeline("laguna_attention_decode_gqa_f16")
            .unwrap();
        let n_h = 72usize;
        let n_kv = cfg.n_head_kv as usize;
        let qb = out_f32(dev, n_h * HEAD_DIM);
        let wn128 = out_f32(dev, HEAD_DIM);
        let rope = RopeCfg::for_layer(&cfg, 1);
        rows.push((
            format!("rope+head_rms ({n_h}h)"),
            bench(&|e| enc_head_rope(e, &rope_pso, &qb, &wn128, n_h, 40, &cfg, rope)),
            n_layers * 2,
        ));
        let gateb = out_f32(dev, n_h);
        let cap = 512usize;
        let kr = mk(n_kv * HEAD_DIM * cap * 2);
        let vr = mk(n_kv * HEAD_DIM * cap * 2);
        let attnb = out_f32(dev, n_h * HEAD_DIM);
        rows.push((
            format!("gqa attn ({n_h}h, kc=40)"),
            bench(&|e| {
                enc_gqa(
                    e, &gqa_pso, &qb, &gateb, &kr, &vr, &attnb, n_h, n_kv, cap, 0, 40, 0.08,
                )
            }),
            n_layers,
        ));
        let kvw = (n_kv * HEAD_DIM) as u32;
        let kb = out_f32(dev, n_kv * HEAD_DIM);
        rows.push((
            format!("kv_store ({kv_dim})"),
            bench(&|e| enc_kv_store(e, &glue.kv_store, &kb, &kb, &kr, &vr, 0, kvw)),
            n_layers,
        ));

        rows.sort_by(|a, b| (b.1 * b.2 as f64).partial_cmp(&(a.1 * a.2 as f64)).unwrap());
        let total: f64 = rows.iter().map(|(_, ms, c)| ms * *c as f64).sum();
        eprintln!("=== laguna decode per-kernel profile (per-token) ===");
        for (label, ms, count) in &rows {
            let contrib = ms * *count as f64;
            eprintln!("  {contrib:7.2} ms  ({count:>3}× {ms:6.3} ms)  {label}");
        }
        eprintln!(
            "  ------ measured-kernel total ≈ {total:.1} ms/token ({:.1} tok/s if kernels only)",
            1000.0 / total.max(1e-6)
        );
        Ok(())
    }

    /// Resident, chained decode step: `h` stays a GPU buffer; each layer's ops
    /// chain into 2 command buffers (attention+norms, then MoE), the only host
    /// round-trip being the router logits (`xf` read once/layer for top-k on CPU).
    fn decode_step(&mut self, tok: usize) -> Result<Vec<f32>> {
        self.ensure_gpu()?;
        let r = self.r; // copies the &'r reference — does not borrow self
        let cfg = r.cfg.clone();
        let g = &r.g;
        let d = &r.d;
        let dev = d.metal_device();
        let queue = d.laguna_queue();
        let hidden = cfg.d_model as usize;
        let vocab = cfg.vocab_size as usize;
        let n_head_kv = cfg.n_head_kv as usize;
        let kv_width = n_head_kv * HEAD_DIM;
        let n_layers = cfg.n_layers as usize;
        let n_expert = cfg.n_expert as usize;
        let n_used = cfg.n_expert_used as usize;
        let expert_ff = cfg.expert_ff as usize;
        let shared_ff = cfg.shared_ff as usize;
        let dense_ff = cfg.dense_ff as usize;
        let pos = self.n_pos;
        let cap = self.cap;
        let scale = 1.0 / (HEAD_DIM as f32).sqrt();
        // DS4_LAGUNA_FUSED_ROUTER=1 folds the router matvec and top-k into one
        // dispatch. Default OFF: measured 2.7x SLOWER on an M1 Ultra (see the
        // numbers on lag_router_fused). The flag exists so the experiment is
        // repeatable on other hardware, not because it is expected to win.
        let fused_router = std::env::var("DS4_LAGUNA_FUSED_ROUTER")
            .map(|v| v == "1")
            .unwrap_or(false);
        let max_nh = cfg.head_count.iter().copied().max().unwrap_or(0) as usize;
        let max_qdim = max_nh * HEAD_DIM;

        // Pre-fetch cached norm + router weight buffers (borrows &mut self.norm_bufs;
        // released before the encoder). Router weight/bias per MoE layer.
        struct LN {
            attn: Buffer,
            ffn: Buffer,
            qn: Buffer,
            kn: Buffer,
            router_w: Option<Buffer>,
            bias: Option<Buffer>,
        }
        let mut lns: Vec<LN> = Vec::with_capacity(n_layers);
        for layer in 0..n_layers {
            let attn = norm_buf(d, g, &mut self.norm_bufs, &wname(layer, "attn_norm"))?;
            let ffn = norm_buf(d, g, &mut self.norm_bufs, &wname(layer, "ffn_norm"))?;
            let qn = norm_buf(d, g, &mut self.norm_bufs, &wname(layer, "attn_q_norm"))?;
            let kn = norm_buf(d, g, &mut self.norm_bufs, &wname(layer, "attn_k_norm"))?;
            let (router_w, bias) = if (layer as u32) >= cfg.leading_dense {
                let rw = norm_buf(d, g, &mut self.norm_bufs, &wname(layer, "ffn_gate_inp"))?;
                let bname = format!("blk.{layer}.exp_probs_b.bias");
                let b = match norm_buf(d, g, &mut self.norm_bufs, &bname) {
                    Ok(b) => b,
                    Err(_) => {
                        let key = format!("__zerobias_{layer}");
                        if !self.norm_bufs.contains_key(&key) {
                            let z = f32_buf(d, &vec![0.0f32; n_expert]);
                            self.norm_bufs.insert(key.clone(), z);
                        }
                        self.norm_bufs.get(&key).unwrap().clone()
                    }
                };
                (Some(rw), Some(b))
            } else {
                (None, None)
            };
            lns.push(LN {
                attn,
                ffn,
                qn,
                kn,
                router_w,
                bias,
            });
        }
        let out_norm_b = norm_buf(d, g, &mut self.norm_bufs, "output_norm.weight")?;

        let glue = self.glue.as_ref().unwrap();
        let rope_pso = d
            .laguna_pipeline("laguna_head_rms_norm_rope_neox")
            .ok_or_else(|| anyhow!("rope pso"))?;
        let mv = MvSet::build(d)?;
        let gqa_pso = d
            .laguna_pipeline("laguna_attention_decode_gqa_f16")
            .ok_or_else(|| anyhow!("gqa pso"))?;

        // EVERY non-expert matvec below goes through `laguna_q8_0_matvec_f32`,
        // unconditionally — the quant type is never consulted. Our own Laguna S
        // 2.1 recipe puts attention, dense FFN, shared experts, lm_head and
        // token_embd all at Q8_0, so that held silently.
        //
        // Stock upstream Laguna GGUFs do NOT. Laguna XS 2.1 Q4_K_L ships
        // attn_q=Q6_K, attn_output=Q5_K, attn_gate=Q4_K, ffn_down=Q6_K, and the
        // q8_0 kernel then reads those bytes as 34-byte Q8_0 blocks. There is no
        // crash and no wrong-size error — just structured garbage that reaches
        // the sampler as "no finite logit (NaN/Inf)", which points at the sampler
        // rather than at the weights and cost a long bisect to localise.
        //
        // Only token_embd was checked, so the file that tripped that check got a
        // clear message while the ones that got past it did not. Check the whole
        // contract, and name the offending tensor and its actual type.
        {
            let (_, lm_tt, _) = g.raw_handle("output.weight")?;
            anyhow::ensure!(
                matches!(lm_tt, GgmlType::Q8_0 | GgmlType::Q6_K | GgmlType::Q5_K | GgmlType::Q4_K),
                "output.weight: laguna's lm_head matvec supports Q8_0, Q6_K, Q5_K and Q4_K, got {lm_tt:?}"
            );
        }
        for layer in 0..cfg.n_layers as usize {
            // The LEADING DENSE layers run their FFN through the same q8_0
            // matvec (see the `layer < leading_dense` branch below), so their
            // ffn_gate/up/down are part of this contract too. Checked only on
            // those layers: on MoE layers the same three names refer to the
            // ROUTED expert tensors' dense siblings, which are absent, and on
            // the layers where they do exist as `*_exps` they dispatch by type.
            let dense_ffn: &[&str] = if (layer as u32) < cfg.leading_dense {
                &["ffn_gate", "ffn_up", "ffn_down"]
            } else {
                &[]
            };
            for base in [
                "attn_q",
                "attn_k",
                "attn_v",
                "attn_gate",
                "attn_output",
                "ffn_gate_shexp",
                "ffn_up_shexp",
                "ffn_down_shexp",
            ]
            .iter()
            .copied()
            .chain(dense_ffn.iter().copied())
            {
                let n = wname(layer, base);
                // Shared-expert tensors are absent on the leading dense layers,
                // and the dense FFN tensors are absent on the MoE layers; a
                // missing tensor is this loop's business only if it IS present.
                if let Ok((_, tt, _)) = g.raw_handle(&n) {
                    anyhow::ensure!(
                        matches!(tt, GgmlType::Q8_0 | GgmlType::Q6_K | GgmlType::Q5_K | GgmlType::Q4_K),
                        "{n}: laguna's non-expert matvec supports Q8_0, Q6_K, Q5_K and Q4_K, got {tt:?}. \
                         Re-quantize this tensor (routed experts may be Q2_K/Q3_K/Q4_K)."
                    );
                }
            }
        }

        // Embedding row → resident h.
        let (embd_bytes, embd_ttype, _) = g.raw_handle("token_embd.weight")?;
        anyhow::ensure!(embd_ttype == GgmlType::Q8_0, "token_embd expected Q8_0");
        let embd_row_bytes = hidden / QK8 * BLK_Q8_0;
        let h_cpu = dequant_q8_0_row(
            &embd_bytes[tok * embd_row_bytes..(tok + 1) * embd_row_bytes],
            hidden,
        );
        let h_buf = f32_buf(d, &h_cpu);

        // Scratch buffers, allocated once, reused across layers (serial encoder → safe ordering).
        let xn = out_f32(dev, hidden);
        let q = out_f32(dev, max_qdim);
        let k = out_f32(dev, kv_width);
        let v = out_f32(dev, kv_width);
        let gate = out_f32(dev, max_nh.max(1));
        let attn = out_f32(dev, max_qdim);
        let proj = out_f32(dev, hidden);
        let xf = out_f32(dev, hidden);
        let rlogits = out_f32(dev, n_expert);
        let sel = dev.new_buffer((n_used * 4) as u64, MTLResourceOptions::StorageModeShared);
        let wts = out_f32(dev, n_used);
        let mid = out_f32(dev, n_used * expert_ff);
        let routed = out_f32(dev, hidden);
        let shg = out_f32(dev, shared_ff);
        let shu = out_f32(dev, shared_ff);
        let shmid = out_f32(dev, shared_ff);
        let shout = out_f32(dev, hidden);
        let dgate = out_f32(dev, dense_ff);
        let dup = out_f32(dev, dense_ff);
        let dmid = out_f32(dev, dense_ff);
        let dffout = out_f32(dev, hidden);
        let hf = out_f32(dev, hidden);
        let wlm = qweight(d, g, "output.weight")?;
        let logits_buf = out_f32(dev, vocab);

        // ── ONE command buffer / token: all layers + final norm + lm_head chained. ──
        let cb = queue.new_command_buffer();
        let e = cb.new_compute_command_encoder();
        for layer in 0..n_layers {
            let ln = &lns[layer];
            let n_head = cfg.head_count(layer) as usize;
            let q_dim = n_head * HEAD_DIM;
            let rope = RopeCfg::for_layer(&cfg, layer);
            let wq = qweight(d, g, &wname(layer, "attn_q"))?;
            let wk = qweight(d, g, &wname(layer, "attn_k"))?;
            let wv = qweight(d, g, &wname(layer, "attn_v"))?;
            let wgw = qweight(d, g, &wname(layer, "attn_gate"))?;
            let wo = qweight(d, g, &wname(layer, "attn_output"))?;
            let total_pos = pos + 1;
            let win = if cfg.is_swa(layer) && cfg.sliding_window > 0 {
                (cfg.sliding_window as usize).min(total_pos)
            } else {
                total_pos
            };
            let key_start = total_pos - win;

            enc_rms_norm(e, &glue.rms_norm_mul, &h_buf, &ln.attn, &xn, hidden);
            enc_matvec(e, &mv, &wq, &xn, &q, hidden, q_dim)?;
            enc_matvec(e, &mv, &wk, &xn, &k, hidden, kv_width)?;
            enc_matvec(e, &mv, &wv, &xn, &v, hidden, kv_width)?;
            enc_matvec(e, &mv, &wgw, &xn, &gate, hidden, n_head)?;
            enc_head_rope(e, &rope_pso, &q, &ln.qn, n_head, pos, &cfg, rope);
            enc_head_rope(e, &rope_pso, &k, &ln.kn, n_head_kv, pos, &cfg, rope);
            enc_kv_store(
                e,
                &glue.kv_store,
                &k,
                &v,
                &self.kring[layer],
                &self.vring[layer],
                (pos % cap) as u32,
                kv_width as u32,
            );
            enc_gqa(
                e,
                &gqa_pso,
                &q,
                &gate,
                &self.kring[layer],
                &self.vring[layer],
                &attn,
                n_head,
                n_head_kv,
                cap,
                key_start,
                win,
                scale,
            );
            enc_matvec(e, &mv, &wo, &attn, &proj, q_dim, hidden)?;
            // FUSED: h += proj, then xf = rmsnorm(h) * ffn_norm. Two dispatches
            // became one; bit-identical (same add, same reduction).
            enc_add_rms_norm(e, &glue.add_rms_norm, &h_buf, &proj, &ln.ffn, &xf, hidden);

            if (layer as u32) < cfg.leading_dense {
                enc_matvec(
                    e,
                    &mv,
                    &qweight(d, g, &wname(layer, "ffn_gate"))?,
                    &xf,
                    &dgate,
                    hidden,
                    dense_ff,
                )?;
                enc_matvec(
                    e,
                    &mv,
                    &qweight(d, g, &wname(layer, "ffn_up"))?,
                    &xf,
                    &dup,
                    hidden,
                    dense_ff,
                )?;
                enc_silu_mul(e, &glue.silu_mul, &dgate, &dup, &dmid, dense_ff);
                enc_matvec(
                    e,
                    &mv,
                    &qweight(d, g, &wname(layer, "ffn_down"))?,
                    &dmid,
                    &dffout,
                    dense_ff,
                    hidden,
                )?;
                enc_vec_add(e, &glue.vec_add, &h_buf, &dffout, hidden);
                continue;
            }

            // GPU router: logits = ffn_gate_inp·xf → top-k (sigmoid+bias, pre-bias-norm×scale).
            //
            // One dispatch or two. The fused kernel drops a launch per MoE layer
            // but confines the logits matvec to a single threadgroup; the split
            // pair spreads that matvec over 256. Which wins is a property of the
            // machine, so it is a flag with a MEASURED default rather than an
            // assumption -- see the comment on lag_router_fused.
            if fused_router {
                enc_router_fused(
                    e,
                    &glue.router_fused,
                    ln.router_w.as_ref().unwrap(),
                    &xf,
                    ln.bias.as_ref().unwrap(),
                    &sel,
                    &wts,
                    hidden,
                    n_expert,
                    n_used,
                    cfg.expert_weights_scale,
                    cfg.expert_weights_norm,
                );
            } else {
                enc_f32_matvec(
                    e,
                    &glue.f32_matvec,
                    ln.router_w.as_ref().unwrap(),
                    &xf,
                    &rlogits,
                    hidden,
                    n_expert,
                );
                enc_router_topk(
                    e,
                    &glue.router_topk,
                    &rlogits,
                    ln.bias.as_ref().unwrap(),
                    &sel,
                    &wts,
                    n_expert,
                    n_used,
                    cfg.expert_weights_scale,
                    cfg.expert_weights_norm,
                );
            }

            // Routed experts (Q2_K/Q3_K) pair-swiglu → mid, down → routed.
            let (gate_bytes, gt, gate_nelem) = g.raw_handle(&wname(layer, "ffn_gate_exps"))?;
            let (up_bytes, _, _) = g.raw_handle(&wname(layer, "ffn_up_exps"))?;
            // The DOWN projection has its OWN quant type. Deriving its strides and
            // its kernel from the GATE type held silently for every model we ship
            // -- our Laguna S recipe quantizes gate/up/down alike -- and is wrong
            // for every stock upstream Laguna GGUF, which pairs q4_K gate/up with
            // a q6_K down. The result was q6_K bytes read as 144 B q4_K blocks by
            // the q4_K kernel: no error, just NaN logits at the sampler.
            let (down_bytes, dt, _) = g.raw_handle(&wname(layer, "ffn_down_exps"))?;
            let bs = gt.block_size();
            let ts = gt.type_size();
            let (dbs, dts) = (dt.block_size(), dt.type_size());
            let gate_row_bytes = (hidden / bs * ts) as u64;
            let gate_expert_bytes = ((gate_nelem / n_expert) / bs * ts) as u64;
            let down_row_bytes = (expert_ff / dbs * dts) as u64;
            let down_expert_bytes = ((hidden * expert_ff) / dbs * dts) as u64;
            let mid_stride = (n_used * expert_ff) as u32;
            let gbuf = d.laguna_weight_buf(gate_bytes);
            let ubuf = d.laguna_weight_buf(up_bytes);
            let dbuf = d.laguna_weight_buf(down_bytes);
            let pair_pso = d
                .laguna_pipeline(routed_pipeline_name(gt, true)?)
                .ok_or_else(|| anyhow!("pair pso"))?;
            let down_pso = d
                .laguna_pipeline(routed_pipeline_name(dt, false)?)
                .ok_or_else(|| anyhow!("down pso"))?;
            let rows_per_tg: u64 = if gt == GgmlType::Q2_K { 8 } else { 4 };
            let down_rows_per_tg: u64 = if dt == GgmlType::Q2_K { 8 } else { 4 };
            let pair_args = GlmRoutedMoeArgs {
                in_dim: hidden as u32,
                mid_dim: expert_ff as u32,
                out_dim: 0,
                n_total_expert: n_expert as u32,
                n_expert_used: n_used as u32,
                n_tokens: 1,
                mid_token_stride: mid_stride,
                down_type: 0,
                tp_rank: 0,
                tp_world: 0,
                tp_expert_base: 0,
                gate_expert_bytes,
                gate_row_bytes,
                up_expert_bytes: gate_expert_bytes,
                up_row_bytes: gate_row_bytes,
                down_expert_bytes: 0,
                down_row_bytes: 0,
            };
            let down_args = GlmRoutedMoeArgs {
                in_dim: 0,
                mid_dim: expert_ff as u32,
                out_dim: hidden as u32,
                n_total_expert: n_expert as u32,
                n_expert_used: n_used as u32,
                n_tokens: 1,
                mid_token_stride: mid_stride,
                down_type: 0,
                tp_rank: 0,
                tp_world: 0,
                tp_expert_base: 0,
                gate_expert_bytes: 0,
                gate_row_bytes: 0,
                up_expert_bytes: 0,
                up_row_bytes: 0,
                down_expert_bytes,
                down_row_bytes,
            };
            e.set_compute_pipeline_state(&pair_pso);
            e.set_buffer(0, Some(&gbuf), 0);
            e.set_buffer(1, Some(&ubuf), 0);
            e.set_buffer(2, Some(&xf), 0);
            e.set_buffer(3, Some(&sel), 0);
            e.set_buffer(4, Some(&wts), 0);
            e.set_buffer(5, Some(&mid), 0);
            e.set_bytes(
                6,
                std::mem::size_of::<GlmRoutedMoeArgs>() as u64,
                &pair_args as *const _ as *const _,
            );
            e.dispatch_thread_groups(
                MTLSize {
                    width: (expert_ff as u64 + rows_per_tg - 1) / rows_per_tg,
                    height: n_used as u64,
                    depth: 1,
                },
                MTLSize {
                    width: 64,
                    height: 1,
                    depth: 1,
                },
            );
            e.set_compute_pipeline_state(&down_pso);
            e.set_buffer(0, Some(&dbuf), 0);
            e.set_buffer(1, Some(&sel), 0);
            e.set_buffer(2, Some(&mid), 0);
            e.set_buffer(3, Some(&routed), 0);
            e.set_bytes(
                4,
                std::mem::size_of::<GlmRoutedMoeArgs>() as u64,
                &down_args as *const _ as *const _,
            );
            e.dispatch_thread_groups(
                MTLSize {
                    width: (hidden as u64 + down_rows_per_tg - 1) / down_rows_per_tg,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: 64,
                    height: 1,
                    depth: 1,
                },
            );

            // Shared expert (Q8_0).
            enc_matvec(
                e,
                &mv,
                &qweight(d, g, &wname(layer, "ffn_gate_shexp"))?,
                &xf,
                &shg,
                hidden,
                shared_ff,
            )?;
            enc_matvec(
                e,
                &mv,
                &qweight(d, g, &wname(layer, "ffn_up_shexp"))?,
                &xf,
                &shu,
                hidden,
                shared_ff,
            )?;
            enc_silu_mul(e, &glue.silu_mul, &shg, &shu, &shmid, shared_ff);
            enc_matvec(
                e,
                &mv,
                &qweight(d, g, &wname(layer, "ffn_down_shexp"))?,
                &shmid,
                &shout,
                shared_ff,
                hidden,
            )?;
            // FUSED: h = (h + routed) + shared, one dispatch, same order.
            enc_vec_add2(e, &glue.vec_add2, &h_buf, &routed, &shout, hidden);
        }
        // Final norm + lm_head, same cb.
        enc_rms_norm(e, &glue.rms_norm_mul, &h_buf, &out_norm_b, &hf, hidden);
        enc_matvec(e, &mv, &wlm, &hf, &logits_buf, hidden, vocab)?;
        e.end_encoding();
        cb.commit();
        cb.wait_until_completed();

        self.n_pos += 1;
        let logits =
            unsafe { std::slice::from_raw_parts(logits_buf.contents() as *const f32, vocab) }
                .to_vec();
        Ok(logits)
    }
}

/// FFN/MoE for one layer → a resident output buffer [hidden] (h += this).
fn encode_ffn(
    r: &LagunaDecodeRunner,
    glue: &Glue,
    layer: usize,
    xf: &Buffer,
    xf_cpu: &[f32],
    hidden: usize,
) -> Result<Buffer> {
    let cfg = &r.cfg;
    let g = &r.g;
    let d = &r.d;
    let dev = d.metal_device();
    let queue = d.laguna_queue();
    let mv = MvSet::build(d)?;

    if layer < cfg.leading_dense as usize {
        // Dense Q8_0 gate/up/down.
        let dff = cfg.dense_ff as usize;
        let wgate = qweight(d, g, &wname(layer, "ffn_gate"))?;
        let wup = qweight(d, g, &wname(layer, "ffn_up"))?;
        let wdown = qweight(d, g, &wname(layer, "ffn_down"))?;
        let gate = out_f32(dev, dff);
        let up = out_f32(dev, dff);
        let mid = out_f32(dev, dff);
        let out = out_f32(dev, hidden);
        let cb = queue.new_command_buffer();
        let e = cb.new_compute_command_encoder();
        enc_matvec(e, &mv, &wgate, xf, &gate, hidden, dff)?;
        enc_matvec(e, &mv, &wup, xf, &up, hidden, dff)?;
        enc_silu_mul(e, &glue.silu_mul, &gate, &up, &mid, dff);
        enc_matvec(e, &mv, &wdown, &mid, &out, dff, hidden)?;
        e.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        return Ok(out);
    }

    // Routed MoE + shared expert.
    let n_exp = cfg.n_expert as usize;
    let n_used = cfg.n_expert_used as usize;
    let expert_ff = cfg.expert_ff as usize;
    let shared_ff = cfg.shared_ff as usize;

    // Router (CPU).
    let router_w = g.dequant_name(&wname(layer, "ffn_gate_inp"))?;
    let bias = g
        .dequant_name(&format!("blk.{layer}.exp_probs_b.bias"))
        .unwrap_or_else(|_| vec![0.0; n_exp]);
    let mut scores: Vec<(usize, f32, f32)> = (0..n_exp)
        .map(|e| {
            let mut s = 0.0f32;
            for i in 0..hidden {
                s += router_w[e * hidden + i] * xf_cpu[i];
            }
            let p = 1.0 / (1.0 + (-s).exp());
            (e, p, p + bias.get(e).copied().unwrap_or(0.0))
        })
        .collect();
    scores.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap());
    scores.truncate(n_used);
    let wsum: f32 = scores.iter().map(|(_, p, _)| *p).sum::<f32>().max(1e-20);
    let selected: Vec<i32> = scores.iter().map(|(e, _, _)| *e as i32).collect();
    let weights: Vec<f32> = scores
            .iter()
            .map(|(_, p, _)| if cfg.expert_weights_norm { p / wsum } else { *p } * cfg.expert_weights_scale)
            .collect();
    let sel_buf = dev.new_buffer_with_data(
        selected.as_ptr() as *const _,
        (selected.len() * 4) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    let w_buf = f32_buf(d, &weights);

    // Routed expert weights (Q2_K/Q3_K), expert-byte strides from raw_handle.
    let (gate_bytes, gt, gate_nelem) = g.raw_handle(&wname(layer, "ffn_gate_exps"))?;
    let (up_bytes, _, _) = g.raw_handle(&wname(layer, "ffn_up_exps"))?;
    // The DOWN projection has its OWN quant type. Deriving its strides and
    // its kernel from the GATE type held silently for every model we ship
    // -- our Laguna S recipe quantizes gate/up/down alike -- and is wrong
    // for every stock upstream Laguna GGUF, which pairs q4_K gate/up with
    // a q6_K down. The result was q6_K bytes read as 144 B q4_K blocks by
    // the q4_K kernel: no error, just NaN logits at the sampler.
    let (down_bytes, dt, _) = g.raw_handle(&wname(layer, "ffn_down_exps"))?;
    let bs = gt.block_size();
    let ts = gt.type_size();
    let (dbs, dts) = (dt.block_size(), dt.type_size());
    let per_expert_gate = gate_nelem / n_exp;
    let gate_row_bytes = (hidden / bs * ts) as u64;
    let gate_expert_bytes = (per_expert_gate / bs * ts) as u64;
    let down_row_bytes = (expert_ff / dbs * dts) as u64;
    let down_expert_bytes = ((hidden * expert_ff) / dbs * dts) as u64;
    let mid_stride = n_used * expert_ff;

    let gbuf = d.laguna_weight_buf(gate_bytes);
    let ubuf = d.laguna_weight_buf(up_bytes);
    let dbuf = d.laguna_weight_buf(down_bytes);
    let midbuf = dev.new_buffer(
        (mid_stride * 4) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    let routed = out_f32(dev, hidden);
    // Shared expert (Q8_0).
    let wsg = qweight(d, g, &wname(layer, "ffn_gate_shexp"))?;
    let wsu = qweight(d, g, &wname(layer, "ffn_up_shexp"))?;
    let wsd = qweight(d, g, &wname(layer, "ffn_down_shexp"))?;
    let shg = out_f32(dev, shared_ff);
    let shu = out_f32(dev, shared_ff);
    let shmid = out_f32(dev, shared_ff);
    let shout = out_f32(dev, hidden);

    let pair_name = routed_pipeline_name(gt, true)?;
    let down_name = routed_pipeline_name(dt, false)?;
    let pair_pso = d
        .laguna_pipeline(pair_name)
        .ok_or_else(|| anyhow!("pair pso {pair_name}"))?;
    let down_pso = d
        .laguna_pipeline(down_name)
        .ok_or_else(|| anyhow!("down pso {down_name}"))?;
    let rows_per_tg: u64 = if gt == GgmlType::Q2_K { 8 } else { 4 };
    let down_rows_per_tg: u64 = if dt == GgmlType::Q2_K { 8 } else { 4 };

    let pair_args = GlmRoutedMoeArgs {
        in_dim: hidden as u32,
        mid_dim: expert_ff as u32,
        out_dim: 0,
        n_total_expert: n_exp as u32,
        n_expert_used: n_used as u32,
        n_tokens: 1,
        mid_token_stride: mid_stride as u32,
        down_type: 0,
        tp_rank: 0,
        tp_world: 0,
        tp_expert_base: 0,
        gate_expert_bytes,
        gate_row_bytes,
        up_expert_bytes: gate_expert_bytes,
        up_row_bytes: gate_row_bytes,
        down_expert_bytes: 0,
        down_row_bytes: 0,
    };
    let down_args = GlmRoutedMoeArgs {
        in_dim: 0,
        mid_dim: expert_ff as u32,
        out_dim: hidden as u32,
        n_total_expert: n_exp as u32,
        n_expert_used: n_used as u32,
        n_tokens: 1,
        mid_token_stride: mid_stride as u32,
        down_type: 0,
        tp_rank: 0,
        tp_world: 0,
        tp_expert_base: 0,
        gate_expert_bytes: 0,
        gate_row_bytes: 0,
        up_expert_bytes: 0,
        up_row_bytes: 0,
        down_expert_bytes,
        down_row_bytes,
    };

    let cb = queue.new_command_buffer();
    let e = cb.new_compute_command_encoder();
    // routed gate+up swiglu → mid
    e.set_compute_pipeline_state(&pair_pso);
    e.set_buffer(0, Some(&gbuf), 0);
    e.set_buffer(1, Some(&ubuf), 0);
    e.set_buffer(2, Some(xf), 0);
    e.set_buffer(3, Some(&sel_buf), 0);
    e.set_buffer(4, Some(&w_buf), 0);
    e.set_buffer(5, Some(&midbuf), 0);
    e.set_bytes(
        6,
        std::mem::size_of::<GlmRoutedMoeArgs>() as u64,
        &pair_args as *const _ as *const _,
    );
    e.dispatch_thread_groups(
        MTLSize {
            width: (expert_ff as u64 + rows_per_tg - 1) / rows_per_tg,
            height: n_used as u64,
            depth: 1,
        },
        MTLSize {
            width: 64,
            height: 1,
            depth: 1,
        },
    );
    // routed down → routed
    e.set_compute_pipeline_state(&down_pso);
    e.set_buffer(0, Some(&dbuf), 0);
    e.set_buffer(1, Some(&sel_buf), 0);
    e.set_buffer(2, Some(&midbuf), 0);
    e.set_buffer(3, Some(&routed), 0);
    e.set_bytes(
        4,
        std::mem::size_of::<GlmRoutedMoeArgs>() as u64,
        &down_args as *const _ as *const _,
    );
    e.dispatch_thread_groups(
        MTLSize {
            width: (hidden as u64 + down_rows_per_tg - 1) / down_rows_per_tg,
            height: 1,
            depth: 1,
        },
        MTLSize {
            width: 64,
            height: 1,
            depth: 1,
        },
    );
    // shared expert (Q8_0) gate/up → silu → down
    enc_matvec(e, &mv, &wsg, xf, &shg, hidden, shared_ff)?;
    enc_matvec(e, &mv, &wsu, xf, &shu, hidden, shared_ff)?;
    enc_silu_mul(e, &glue.silu_mul, &shg, &shu, &shmid, shared_ff);
    enc_matvec(e, &mv, &wsd, &shmid, &shout, shared_ff, hidden)?;
    // routed += shared
    enc_vec_add(e, &glue.vec_add, &routed, &shout, hidden);
    e.end_encoding();
    cb.commit();
    cb.wait_until_completed();
    Ok(routed)
}

fn out_f32(dev: &metal::Device, n: usize) -> Buffer {
    dev.new_buffer((n * 4) as u64, MTLResourceOptions::StorageModeShared)
}

/// Cached f32 norm-weight buffer (uploads once per session).
fn norm_buf(
    d: &MetalDispatcher,
    g: &ShardedGguf,
    cache: &mut std::collections::HashMap<String, Buffer>,
    name: &str,
) -> Result<Buffer> {
    if let Some(b) = cache.get(name) {
        return Ok(b.clone());
    }
    let w = g.dequant_name(name)?;
    let b = f32_buf(d, &w);
    cache.insert(name.to_string(), b.clone());
    Ok(b)
}

#[inline]
fn set_u32(e: &metal::ComputeCommandEncoderRef, i: u64, v: u32) {
    e.set_bytes(i, 4, &v as *const _ as *const _);
}

/// Q8_0 dense matvec dispatch into a shared encoder (in=xbuf, out=out_buf).
/// A weight buffer together with the quant type it is stored in.
///
/// The two were separated before: every non-expert matvec ran through
/// `laguna_q8_0_matvec_f32` regardless of what the tensor actually was, so a
/// Q6_K tensor was read as 34-byte Q8_0 blocks. Carrying the type WITH the
/// buffer makes that mismatch unrepresentable rather than merely checked.
pub struct QWeight {
    buf: Buffer,
    tt: GgmlType,
}

fn qweight(d: &MetalDispatcher, g: &ShardedGguf, name: &str) -> Result<QWeight> {
    let (bytes, tt, _) = g.raw_handle(name)?;
    Ok(QWeight { buf: d.laguna_weight_buf(bytes), tt })
}

/// The non-expert matvec pipelines, one per supported quant type.
pub struct MvSet {
    q8_0: metal::ComputePipelineState,
    q6_k: Option<metal::ComputePipelineState>,
    q4_k: Option<metal::ComputePipelineState>,
    q5_k: Option<metal::ComputePipelineState>,
}

impl MvSet {
    fn build(d: &MetalDispatcher) -> Result<Self> {
        Ok(Self {
            q8_0: d
                .laguna_pipeline("laguna_q8_0_matvec_f32")
                .ok_or_else(|| anyhow!("mv pso"))?,
            // Emitted by tile-rs alongside the q8_0 one; absent only on an old
            // metallib, in which case Q6_K weights are rejected rather than
            // silently misread.
            q6_k: d.laguna_pipeline("laguna_q6_K_matmul_f32"),
            q4_k: d.laguna_pipeline("laguna_q4_K_matvec_f32"),
            q5_k: d.laguna_pipeline("laguna_q5_K_matvec_f32"),
        })
    }

    /// (pipeline, block elems, block bytes, rows per threadgroup, threads).
    ///
    /// The geometry belongs to the KERNEL and is not shared: the q8_0 kernel is
    /// NR0=4 rows x NSG=4 simdgroups = 16 rows / 128 threads, the q6_K one is
    /// rows_per_simd=2 x simd_groups=2 = 4 rows / 64 threads. Dispatching one
    /// with the other's grid silently computes part of the output.
    fn select(
        &self,
        tt: GgmlType,
    ) -> Result<(&metal::ComputePipelineState, usize, usize, u64, u64)> {
        match tt {
            GgmlType::Q8_0 => Ok((&self.q8_0, QK8, BLK_Q8_0, 16, 128)),
            GgmlType::Q6_K => self
                .q6_k
                .as_ref()
                .map(|p| (p, 256usize, 210usize, 4u64, 64u64))
                .ok_or_else(|| anyhow!("laguna_q6_K_matmul_f32 missing from the metallib")),
            // block_q5_K = 176 B / 256 elems; same 4 rows / 64 threads.
            GgmlType::Q5_K => self
                .q5_k
                .as_ref()
                .map(|p| (p, 256usize, 176usize, 4u64, 64u64))
                .ok_or_else(|| anyhow!("laguna_q5_K_matvec_f32 missing from the metallib")),
            // block_q4_K = 144 B / 256 elems; NSG=2 x nr0=2 = 4 rows / 64 threads.
            GgmlType::Q4_K => self
                .q4_k
                .as_ref()
                .map(|p| (p, 256usize, 144usize, 4u64, 64u64))
                .ok_or_else(|| anyhow!("laguna_q4_K_matvec_f32 missing from the metallib")),
            other => Err(anyhow!(
                "laguna non-expert matvec: unsupported quant {other:?} (supported: Q8_0, Q6_K, Q5_K, Q4_K)"
            )),
        }
    }
}

fn enc_matvec(
    e: &metal::ComputeCommandEncoderRef,
    mv: &MvSet,
    w: &QWeight,
    xbuf: &Buffer,
    out_buf: &Buffer,
    in_dim: usize,
    out_dim: usize,
) -> Result<()> {
    let (pso, blk_elems, blk_bytes, rows_per_tg, threads) = mv.select(w.tt)?;
    let row_bytes = (in_dim / blk_elems * blk_bytes) as u64;
    e.set_compute_pipeline_state(pso);
    e.set_buffer(0, Some(&w.buf), 0);
    e.set_buffer(1, Some(xbuf), 0);
    e.set_buffer(2, Some(out_buf), 0);
    set_u32(e, 3, in_dim as u32);
    set_u32(e, 4, out_dim as u32);
    set_u32(e, 5, 1);
    e.set_bytes(6, 8, &row_bytes as *const _ as *const _);
    e.dispatch_thread_groups(
        MTLSize { width: (out_dim as u64).div_ceil(rows_per_tg), height: 1, depth: 1 },
        MTLSize { width: threads, height: 1, depth: 1 },
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn enc_head_rope(
    e: &metal::ComputeCommandEncoderRef,
    pso: &metal::ComputePipelineState,
    xbuf: &Buffer,
    wbuf: &Buffer,
    n_heads: usize,
    pos: usize,
    cfg: &LagunaConfig,
    rope: RopeCfg,
) {
    e.set_compute_pipeline_state(pso);
    e.set_buffer(0, Some(xbuf), 0);
    e.set_buffer(1, Some(wbuf), 0);
    let u_u32 = [
        1u32,
        n_heads as u32,
        HEAD_DIM as u32,
        rope.n_rot,
        pos as u32,
        rope.n_ctx_orig,
    ];
    for (i, v) in u_u32.iter().enumerate() {
        set_u32(e, (2 + i) as u64, *v);
    }
    let u_f32 = [
        cfg.rms_eps,
        rope.freq_base,
        rope.freq_scale,
        rope.ext_factor,
        rope.attn_factor,
        rope.beta_fast,
        rope.beta_slow,
    ];
    for (i, v) in u_f32.iter().enumerate() {
        e.set_bytes((8 + i) as u64, 4, v as *const _ as *const _);
    }
    e.dispatch_thread_groups(
        MTLSize {
            width: n_heads as u64,
            height: 1,
            depth: 1,
        },
        MTLSize {
            width: HEAD_DIM as u64,
            height: 1,
            depth: 1,
        },
    );
}

#[allow(clippy::too_many_arguments)]
fn enc_gqa(
    e: &metal::ComputeCommandEncoderRef,
    pso: &metal::ComputePipelineState,
    q: &Buffer,
    gate: &Buffer,
    kring: &Buffer,
    vring: &Buffer,
    out: &Buffer,
    n_head: usize,
    n_head_kv: usize,
    cache_cap: usize,
    key_start: usize,
    key_count: usize,
    scale: f32,
) {
    e.set_compute_pipeline_state(pso);
    e.set_buffer(0, Some(q), 0);
    e.set_buffer(1, Some(gate), 0);
    e.set_buffer(2, Some(kring), 0);
    e.set_buffer(3, Some(vring), 0);
    e.set_buffer(4, Some(out), 0);
    set_u32(e, 5, n_head as u32);
    set_u32(e, 6, n_head_kv as u32);
    set_u32(e, 7, HEAD_DIM as u32);
    set_u32(e, 8, cache_cap as u32);
    set_u32(e, 9, key_start as u32);
    set_u32(e, 10, key_count as u32);
    e.set_bytes(11, 4, &scale as *const _ as *const _);
    e.dispatch_thread_groups(
        MTLSize {
            width: n_head as u64,
            height: 1,
            depth: 1,
        },
        MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        },
    );
}

fn enc_rms_norm(
    e: &metal::ComputeCommandEncoderRef,
    pso: &metal::ComputePipelineState,
    x: &Buffer,
    w: &Buffer,
    out: &Buffer,
    n: usize,
) {
    e.set_compute_pipeline_state(pso);
    e.set_buffer(0, Some(x), 0);
    e.set_buffer(1, Some(w), 0);
    e.set_buffer(2, Some(out), 0);
    set_u32(e, 3, n as u32);
    let eps = 1e-6f32; // caller uses cfg.rms_eps; laguna eps ~1e-6 (see LagunaConfig)
    e.set_bytes(4, 4, &eps as *const _ as *const _);
    // one threadgroup, up to 1024 threads (matches sh[1024]).
    let tg = (n as u64).min(1024).max(1);
    e.dispatch_thread_groups(
        MTLSize {
            width: 1,
            height: 1,
            depth: 1,
        },
        MTLSize {
            width: tg,
            height: 1,
            depth: 1,
        },
    );
}

fn enc_f32_matvec(
    e: &metal::ComputeCommandEncoderRef,
    pso: &metal::ComputePipelineState,
    w: &Buffer,
    x: &Buffer,
    out: &Buffer,
    in_dim: usize,
    out_dim: usize,
) {
    e.set_compute_pipeline_state(pso);
    e.set_buffer(0, Some(w), 0);
    e.set_buffer(1, Some(x), 0);
    e.set_buffer(2, Some(out), 0);
    set_u32(e, 3, in_dim as u32);
    set_u32(e, 4, out_dim as u32);
    // One simdgroup (32 lanes) per output row → out_dim threadgroups × 32 threads.
    e.dispatch_thread_groups(
        MTLSize {
            width: out_dim as u64,
            height: 1,
            depth: 1,
        },
        MTLSize {
            width: 32,
            height: 1,
            depth: 1,
        },
    );
}

#[allow(clippy::too_many_arguments)]
fn enc_router_topk(
    e: &metal::ComputeCommandEncoderRef,
    pso: &metal::ComputePipelineState,
    logits: &Buffer,
    bias: &Buffer,
    sel: &Buffer,
    wts: &Buffer,
    n_expert: usize,
    top_k: usize,
    scale: f32,
    norm: bool,
) {
    e.set_compute_pipeline_state(pso);
    e.set_buffer(0, Some(logits), 0);
    e.set_buffer(1, Some(bias), 0);
    e.set_buffer(2, Some(sel), 0);
    e.set_buffer(3, Some(wts), 0);
    set_u32(e, 4, n_expert as u32);
    set_u32(e, 5, top_k as u32);
    e.set_bytes(6, 4, &scale as *const _ as *const _);
    set_u32(e, 7, if norm { 1 } else { 0 });
    e.dispatch_thread_groups(
        MTLSize {
            width: 1,
            height: 1,
            depth: 1,
        },
        MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        },
    );
}

#[allow(clippy::too_many_arguments)]
fn enc_router_fused(
    e: &metal::ComputeCommandEncoderRef,
    pso: &metal::ComputePipelineState,
    w: &Buffer,
    x: &Buffer,
    bias: &Buffer,
    sel: &Buffer,
    wts: &Buffer,
    in_dim: usize,
    n_expert: usize,
    top_k: usize,
    scale: f32,
    norm: bool,
) {
    e.set_compute_pipeline_state(pso);
    e.set_buffer(0, Some(w), 0);
    e.set_buffer(1, Some(x), 0);
    e.set_buffer(2, Some(bias), 0);
    e.set_buffer(3, Some(sel), 0);
    e.set_buffer(4, Some(wts), 0);
    set_u32(e, 5, in_dim as u32);
    set_u32(e, 6, n_expert as u32);
    set_u32(e, 7, top_k as u32);
    e.set_bytes(8, 4, &scale as *const _ as *const _);
    set_u32(e, 9, if norm { 1 } else { 0 });
    // ONE threadgroup: the top-k reduction spans every expert, so it cannot be
    // split. 256 threads = 8 simdgroups, matching lag_router_topk's shape.
    e.dispatch_thread_groups(
        MTLSize { width: 1, height: 1, depth: 1 },
        MTLSize { width: 256, height: 1, depth: 1 },
    );
}

fn enc_vec_add2(
    e: &metal::ComputeCommandEncoderRef,
    pso: &metal::ComputePipelineState,
    a: &Buffer,
    b: &Buffer,
    c: &Buffer,
    n: usize,
) {
    e.set_compute_pipeline_state(pso);
    e.set_buffer(0, Some(a), 0);
    e.set_buffer(1, Some(b), 0);
    e.set_buffer(2, Some(c), 0);
    set_u32(e, 3, n as u32);
    e.dispatch_thread_groups(
        MTLSize { width: ((n + 255) / 256) as u64, height: 1, depth: 1 },
        MTLSize { width: 256, height: 1, depth: 1 },
    );
}

#[allow(clippy::too_many_arguments)]
fn enc_add_rms_norm(
    e: &metal::ComputeCommandEncoderRef,
    pso: &metal::ComputePipelineState,
    x: &Buffer,
    add: &Buffer,
    w: &Buffer,
    out: &Buffer,
    n: usize,
) {
    e.set_compute_pipeline_state(pso);
    e.set_buffer(0, Some(x), 0);
    e.set_buffer(1, Some(add), 0);
    e.set_buffer(2, Some(w), 0);
    e.set_buffer(3, Some(out), 0);
    set_u32(e, 4, n as u32);
    let eps = 1e-6f32;
    e.set_bytes(5, 4, &eps as *const _ as *const _);
    // One threadgroup, like lag_rms_norm_mul -- the reduction is threadgroup-wide.
    let tg = (n as u64).min(1024).max(1);
    e.dispatch_thread_groups(
        MTLSize { width: 1, height: 1, depth: 1 },
        MTLSize { width: tg, height: 1, depth: 1 },
    );
}

fn enc_vec_add(
    e: &metal::ComputeCommandEncoderRef,
    pso: &metal::ComputePipelineState,
    a: &Buffer,
    b: &Buffer,
    n: usize,
) {
    e.set_compute_pipeline_state(pso);
    e.set_buffer(0, Some(a), 0);
    e.set_buffer(1, Some(b), 0);
    set_u32(e, 2, n as u32);
    e.dispatch_thread_groups(
        MTLSize {
            width: ((n + 255) / 256) as u64,
            height: 1,
            depth: 1,
        },
        MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        },
    );
}

fn enc_silu_mul(
    e: &metal::ComputeCommandEncoderRef,
    pso: &metal::ComputePipelineState,
    gate: &Buffer,
    up: &Buffer,
    out: &Buffer,
    n: usize,
) {
    e.set_compute_pipeline_state(pso);
    e.set_buffer(0, Some(gate), 0);
    e.set_buffer(1, Some(up), 0);
    e.set_buffer(2, Some(out), 0);
    set_u32(e, 3, n as u32);
    e.dispatch_thread_groups(
        MTLSize {
            width: ((n + 255) / 256) as u64,
            height: 1,
            depth: 1,
        },
        MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        },
    );
}

#[allow(clippy::too_many_arguments)]
fn enc_kv_store(
    e: &metal::ComputeCommandEncoderRef,
    pso: &metal::ComputePipelineState,
    k: &Buffer,
    v: &Buffer,
    kring: &Buffer,
    vring: &Buffer,
    row: u32,
    width: u32,
) {
    e.set_compute_pipeline_state(pso);
    e.set_buffer(0, Some(k), 0);
    e.set_buffer(1, Some(v), 0);
    e.set_buffer(2, Some(kring), 0);
    e.set_buffer(3, Some(vring), 0);
    set_u32(e, 4, row);
    set_u32(e, 5, width);
    e.dispatch_thread_groups(
        MTLSize {
            width: ((width as u64 + 255) / 256),
            height: 1,
            depth: 1,
        },
        MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        },
    );
}

fn wname(layer: usize, suffix: &str) -> String {
    format!("blk.{layer}.{suffix}.weight")
}

// ── CPU glue ────────────────────────────────────────────────────────────────

fn rms_norm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len();
    let ss: f32 = x.iter().map(|v| v * v).sum::<f32>() / n as f32;
    let inv = 1.0 / (ss + eps).sqrt();
    (0..n).map(|i| x[i] * inv * w[i]).collect()
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign << 31
        } else {
            let mut e = -1i32;
            let mut m = mant;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3ff;
            (sign << 31) | (((e + 127 - 15) as u32) << 23) | (m << 13)
        }
    } else if exp == 0x1f {
        (sign << 31) | 0x7f80_0000 | (mant << 13)
    } else {
        (sign << 31) | ((exp + 127 - 15) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

/// Dequant one Q8_0 row (`dim` elements) from raw block bytes.
fn dequant_q8_0_row(row: &[u8], dim: usize) -> Vec<f32> {
    let mut out = vec![0f32; dim];
    let nblk = dim / QK8;
    for b in 0..nblk {
        let base = b * BLK_Q8_0;
        let d = f16_to_f32(u16::from_le_bytes([row[base], row[base + 1]]));
        for i in 0..QK8 {
            out[b * QK8 + i] = d * (row[base + 2 + i] as i8 as f32);
        }
    }
    out
}

// ── GPU dispatch helpers ──────────────────────────────────────────────────────

/// One binding in dispatch order: a buffer or an inline `set_bytes` uniform.
enum Bind<'a> {
    Buf(&'a Buffer),
    U32(u32),
    U64(u64),
    F32(f32),
}

/// Dispatch a registered laguna pipeline and read back `out_len` f32 from the
/// buffer at binding slot `out_slot`. Correctness-first: own command buffer,
/// wait, read.
fn run(
    d: &MetalDispatcher,
    fn_name: &str,
    binds: &[Bind],
    out_slot: usize,
    out_len: usize,
    grid: MTLSize,
    tg: MTLSize,
) -> Result<Vec<f32>> {
    let pso = d
        .laguna_pipeline(fn_name)
        .ok_or_else(|| anyhow!("laguna pipeline not loaded: {fn_name}"))?;
    let dev = d.metal_device();
    // Materialize an output buffer for the writable slot.
    let out_buf = dev.new_buffer((out_len * 4) as u64, MTLResourceOptions::StorageModeShared);
    let q = d.laguna_queue();
    let cb = q.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    enc.set_compute_pipeline_state(&pso);
    for (i, b) in binds.iter().enumerate() {
        if i == out_slot {
            enc.set_buffer(i as u64, Some(&out_buf), 0);
            continue;
        }
        match b {
            Bind::Buf(buf) => enc.set_buffer(i as u64, Some(buf), 0),
            Bind::U32(v) => enc.set_bytes(i as u64, 4, v as *const _ as *const _),
            Bind::U64(v) => enc.set_bytes(i as u64, 8, v as *const _ as *const _),
            Bind::F32(v) => enc.set_bytes(i as u64, 4, v as *const _ as *const _),
        }
    }
    enc.dispatch_thread_groups(grid, tg);
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();
    let slice = unsafe { std::slice::from_raw_parts(out_buf.contents() as *const f32, out_len) };
    Ok(slice.to_vec())
}

fn f32_buf(d: &MetalDispatcher, data: &[f32]) -> Buffer {
    d.metal_device().new_buffer_with_data(
        data.as_ptr() as *const _,
        (data.len() * 4) as u64,
        MTLResourceOptions::StorageModeShared,
    )
}

/// Dense Q8_0 matvec: `out[out_dim] = dequant_q8_0(weight[out_dim × in_dim]) · x`.
/// Grid: out_dim/(2 rows × 2 simdgroups) threadgroups × 64 threads.
fn matvec_q8_0(
    d: &MetalDispatcher,
    g: &ShardedGguf,
    name: &str,
    x: &[f32],
    out_dim: usize,
) -> Result<Vec<f32>> {
    let (bytes, ttype, _n) = g.raw_handle(name)?;
    anyhow::ensure!(
        ttype == GgmlType::Q8_0,
        "{name}: expected Q8_0, got {ttype:?}"
    );
    let in_dim = x.len();
    let row_bytes = (in_dim / QK8 * BLK_Q8_0) as u64;
    let wbuf = d.laguna_weight_buf(bytes);
    let xbuf = f32_buf(d, x);
    run(
        d,
        "laguna_q8_0_matvec_f32",
        &[
            Bind::Buf(&wbuf),
            Bind::Buf(&xbuf),
            Bind::Buf(&xbuf), // out_slot placeholder (overwritten)
            Bind::U32(in_dim as u32),
            Bind::U32(out_dim as u32),
            Bind::U32(1),
            Bind::U64(row_bytes),
        ],
        2,
        out_dim,
        MTLSize {
            width: ((out_dim + 3) / 4) as u64,
            height: 1,
            depth: 1,
        },
        MTLSize {
            width: 64,
            height: 1,
            depth: 1,
        },
    )
}

/// Batched dense Q8_0 matvec: N independent matvecs that all read the SAME `x`,
/// dispatched into ONE command buffer with a single wait (vs one cb+wait per op —
/// the ~4.5 ms/cb + commit→GPU-idle tax is the decode lever). Bit-identical to N
/// separate `matvec_q8_0` calls. Returns one output Vec per (name, out_dim).
fn matvec_q8_0_batch(
    d: &MetalDispatcher,
    g: &ShardedGguf,
    specs: &[(&str, usize)],
    x: &[f32],
) -> Result<Vec<Vec<f32>>> {
    let pso = d
        .laguna_pipeline("laguna_q8_0_matvec_f32")
        .ok_or_else(|| anyhow!("laguna pipeline not loaded: q8_0_matvec"))?;
    let dev = d.metal_device();
    let in_dim = x.len();
    let row_bytes = (in_dim / QK8 * BLK_Q8_0) as u64;
    let xbuf = f32_buf(d, x);
    // Materialize weight + output buffers, then encode all dispatches into one cb.
    let mut wbufs = Vec::with_capacity(specs.len());
    let mut obufs = Vec::with_capacity(specs.len());
    for &(name, out_dim) in specs {
        let (bytes, ttype, _n) = g.raw_handle(name)?;
        anyhow::ensure!(
            ttype == GgmlType::Q8_0,
            "{name}: expected Q8_0, got {ttype:?}"
        );
        wbufs.push(d.laguna_weight_buf(bytes));
        obufs.push(dev.new_buffer((out_dim * 4) as u64, MTLResourceOptions::StorageModeShared));
    }
    let q = d.laguna_queue();
    let cb = q.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    enc.set_compute_pipeline_state(&pso);
    for (i, &(_name, out_dim)) in specs.iter().enumerate() {
        enc.set_buffer(0, Some(&wbufs[i]), 0);
        enc.set_buffer(1, Some(&xbuf), 0);
        enc.set_buffer(2, Some(&obufs[i]), 0);
        let id = in_dim as u32;
        let od = out_dim as u32;
        let nt = 1u32;
        enc.set_bytes(3, 4, &id as *const _ as *const _);
        enc.set_bytes(4, 4, &od as *const _ as *const _);
        enc.set_bytes(5, 4, &nt as *const _ as *const _);
        enc.set_bytes(6, 8, &row_bytes as *const _ as *const _);
        enc.dispatch_thread_groups(
            MTLSize {
                width: ((out_dim + 3) / 4) as u64,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 64,
                height: 1,
                depth: 1,
            },
        );
    }
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();
    Ok(specs
        .iter()
        .enumerate()
        .map(|(i, &(_n, out_dim))| {
            let s =
                unsafe { std::slice::from_raw_parts(obufs[i].contents() as *const f32, out_dim) };
            s.to_vec()
        })
        .collect())
}

/// Per-layer RoPE configuration (SWA vs global), per antirez ds4.c:47525.
#[derive(Clone, Copy)]
struct RopeCfg {
    n_rot: u32,
    n_ctx_orig: u32,
    freq_base: f32,
    freq_scale: f32,
    ext_factor: f32,
    attn_factor: f32,
    beta_fast: f32,
    beta_slow: f32,
}

impl RopeCfg {
    fn for_layer(cfg: &LagunaConfig, layer: usize) -> Self {
        if cfg.is_swa(layer) {
            // SWA: full-dim RoPE at freq_base_swa, no YaRN.
            RopeCfg {
                n_rot: cfg.rope_dim_swa,
                n_ctx_orig: 0,
                freq_base: cfg.rope_freq_base_swa,
                freq_scale: 1.0,
                ext_factor: 0.0,
                attn_factor: 1.0,
                beta_fast: 0.0,
                beta_slow: 0.0,
            }
        } else {
            // Global: partial RoPE at freq_base with YaRN (ext_factor=1, scale=1/factor).
            RopeCfg {
                n_rot: cfg.rope_dim,
                n_ctx_orig: cfg.yarn_orig_ctx,
                freq_base: cfg.rope_freq_base,
                freq_scale: 1.0 / cfg.yarn_factor.max(1.0),
                ext_factor: 1.0,
                attn_factor: cfg.yarn_attn_factor,
                beta_fast: cfg.yarn_beta_fast,
                beta_slow: cfg.yarn_beta_slow,
            }
        }
    }
}

/// Per-head RMSNorm + NeoX/YaRN partial-RoPE, in place on `x` [n_heads*head_dim].
/// The kernel is IN-PLACE (p0 = x read+write), so we bind `x` at slot 0 and read
/// it back (not the generic fresh-out-buffer `run`).
#[allow(clippy::too_many_arguments)]
fn head_rms_norm_rope(
    d: &MetalDispatcher,
    x: &[f32],
    w_norm: &[f32],
    n_heads: usize,
    pos: usize,
    cfg: &LagunaConfig,
    rope: RopeCfg,
) -> Result<Vec<f32>> {
    let pso = d
        .laguna_pipeline("laguna_head_rms_norm_rope_neox")
        .ok_or_else(|| anyhow!("laguna pipeline not loaded: head_rms_norm_rope_neox"))?;
    let xbuf = f32_buf(d, x);
    let wbuf = f32_buf(d, w_norm);
    let u_u32 = [
        1u32,
        n_heads as u32,
        HEAD_DIM as u32,
        rope.n_rot,
        pos as u32,
        rope.n_ctx_orig,
    ];
    let u_f32 = [
        cfg.rms_eps,
        rope.freq_base,
        rope.freq_scale,
        rope.ext_factor,
        rope.attn_factor,
        rope.beta_fast,
        rope.beta_slow,
    ];
    let q = d.laguna_queue();
    let cb = q.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    enc.set_compute_pipeline_state(&pso);
    enc.set_buffer(0, Some(&xbuf), 0);
    enc.set_buffer(1, Some(&wbuf), 0);
    for (i, v) in u_u32.iter().enumerate() {
        enc.set_bytes((2 + i) as u64, 4, v as *const _ as *const _);
    }
    for (i, v) in u_f32.iter().enumerate() {
        enc.set_bytes((8 + i) as u64, 4, v as *const _ as *const _);
    }
    // Checked dispatch: this kernel's RMSNorm reduces with a power-of-two tree
    // over `scratch[1024]`, so a non-power-of-two or oversized threadgroup would
    // silently compute a partial sum. `HEAD_DIM = 128` satisfies both today; the
    // contract makes that a checked fact rather than a coincidence.
    // See the design notes.
    crate::laguna_launch_check::dispatch_checked(
        &enc,
        "laguna_head_rms_norm_rope_neox",
        MTLSize {
            width: n_heads as u64,
            height: 1,
            depth: 1,
        },
        MTLSize {
            width: HEAD_DIM as u64,
            height: 1,
            depth: 1,
        },
    );
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();
    let slice = unsafe { std::slice::from_raw_parts(xbuf.contents() as *const f32, x.len()) };
    Ok(slice.to_vec())
}

/// GQA decode attention against the (windowed) KV ring for one layer.
#[allow(clippy::too_many_arguments)]
fn gqa_attention(
    d: &MetalDispatcher,
    q: &[f32],
    gate: &[f32],
    k_rows: &[f32],
    v_rows: &[f32],
    n_head: usize,
    n_head_kv: usize,
    key_count: usize,
    scale: f32,
) -> Result<Vec<f32>> {
    let cache_width = n_head_kv * HEAD_DIM;
    // Upload the KV ring as f16 (kernel reads `device const half*`).
    let to_f16 = |rows: &[f32]| -> Vec<u16> { rows.iter().map(|&v| f32_to_f16(v)).collect() };
    let kf16 = to_f16(k_rows);
    let vf16 = to_f16(v_rows);
    let dev = d.metal_device();
    let mk16 = |data: &[u16]| {
        dev.new_buffer_with_data(
            data.as_ptr() as *const _,
            (data.len() * 2) as u64,
            MTLResourceOptions::StorageModeShared,
        )
    };
    let kbuf = mk16(&kf16);
    let vbuf = mk16(&vf16);
    let qbuf = f32_buf(d, q);
    let gbuf = f32_buf(d, gate);
    let _ = cache_width;
    // p0=q, p1=gate, p2=key_cache, p3=value_cache, p4=out; then 7 uniforms.
    // cache_cap = key_count, key_start = 0 (we pass exactly the kept/windowed rows).
    run(
        d,
        "laguna_attention_decode_gqa_f16",
        &[
            Bind::Buf(&qbuf),
            Bind::Buf(&gbuf),
            Bind::Buf(&kbuf),
            Bind::Buf(&vbuf),
            Bind::Buf(&qbuf), // out_slot 4 (fresh buffer materialized by `run`)
            Bind::U32(n_head as u32),
            Bind::U32(n_head_kv as u32),
            Bind::U32(HEAD_DIM as u32),
            Bind::U32(key_count as u32), // cache_cap
            Bind::U32(0),                // key_start
            Bind::U32(key_count as u32), // key_count
            Bind::F32(scale),
        ],
        4,
        n_head * HEAD_DIM,
        MTLSize {
            width: n_head as u64,
            height: 1,
            depth: 1,
        },
        MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        }, // 8 SIMD groups
    )
}

/// One decode step: embed → 48 layers (GQA attn + routed MoE) → final norm → lm_head.
fn laguna_decode_step(
    r: &LagunaDecodeRunner,
    kv: &mut LagunaKvCache,
    tok: usize,
) -> Result<Vec<f32>> {
    let cfg = &r.cfg;
    let g = &r.g;
    let d = &r.d;
    let hidden = cfg.d_model as usize;
    let vocab = cfg.vocab_size as usize;
    let n_head_kv = cfg.n_head_kv as usize;
    let kv_width = n_head_kv * HEAD_DIM;
    let pos = kv.n_pos;
    let scale = 1.0 / (HEAD_DIM as f32).sqrt();

    // Embedding: dequant only token `tok`'s Q8_0 row (not the whole table).
    let (embd_bytes, embd_ttype, _) = g.raw_handle("token_embd.weight")?;
    anyhow::ensure!(embd_ttype == GgmlType::Q8_0, "token_embd expected Q8_0");
    let embd_row_bytes = hidden / QK8 * BLK_Q8_0;
    let mut h: Vec<f32> = dequant_q8_0_row(
        &embd_bytes[tok * embd_row_bytes..(tok + 1) * embd_row_bytes],
        hidden,
    );

    for layer in 0..cfg.n_layers as usize {
        let n_head = cfg.head_count(layer) as usize;
        let q_dim = n_head * HEAD_DIM;
        // Attention block.
        let w_attn_norm = g.dequant_name(&wname(layer, "attn_norm"))?;
        let xn = rms_norm(&h, &w_attn_norm, cfg.rms_eps);

        // q/k/v/gate all read xn → one command buffer, one wait.
        let qkvg = matvec_q8_0_batch(
            d,
            g,
            &[
                (&wname(layer, "attn_q"), q_dim),
                (&wname(layer, "attn_k"), kv_width),
                (&wname(layer, "attn_v"), kv_width),
                (&wname(layer, "attn_gate"), n_head),
            ],
            &xn,
        )?;
        let q = &qkvg[0];
        let k = &qkvg[1];
        let v = &qkvg[2];
        let gate = &qkvg[3];

        let qn_w = g.dequant_name(&wname(layer, "attn_q_norm"))?; // [head_dim]
        let kn_w = g.dequant_name(&wname(layer, "attn_k_norm"))?;
        let rope = RopeCfg::for_layer(cfg, layer);
        let qr = head_rms_norm_rope(d, q, &qn_w, n_head, pos, cfg, rope)?;
        let kr = head_rms_norm_rope(d, k, &kn_w, n_head_kv, pos, cfg, rope)?;

        // Append this position's k/v to the ring.
        kv.k[layer].extend_from_slice(&kr);
        kv.v[layer].extend_from_slice(v);

        // SWA layers attend only to the last `sliding_window` positions; global
        // layers see the full history.
        let total_pos = kv.k[layer].len() / kv_width;
        let win = if cfg.is_swa(layer) && cfg.sliding_window > 0 {
            (cfg.sliding_window as usize).min(total_pos)
        } else {
            total_pos
        };
        let start_row = total_pos - win;
        let k_rows = &kv.k[layer][start_row * kv_width..];
        let v_rows = &kv.v[layer][start_row * kv_width..];

        let attn = gqa_attention(d, &qr, gate, k_rows, v_rows, n_head, n_head_kv, win, scale)?;
        let attn_proj = matvec_q8_0(d, g, &wname(layer, "attn_output"), &attn, hidden)?;
        for i in 0..hidden {
            h[i] += attn_proj[i];
        }

        // FFN / MoE block.
        let w_ffn_norm = g.dequant_name(&wname(layer, "ffn_norm"))?;
        let xf = rms_norm(&h, &w_ffn_norm, cfg.rms_eps);
        let ffn_out = if layer < cfg.leading_dense as usize {
            // Leading dense block (Q8_0 gate/up/down); gate+up batched.
            let gu = matvec_q8_0_batch(
                d,
                g,
                &[
                    (&wname(layer, "ffn_gate"), cfg.dense_ff as usize),
                    (&wname(layer, "ffn_up"), cfg.dense_ff as usize),
                ],
                &xf,
            )?;
            let mid: Vec<f32> = (0..cfg.dense_ff as usize)
                .map(|i| silu(gu[0][i]) * gu[1][i])
                .collect();
            matvec_q8_0(d, g, &wname(layer, "ffn_down"), &mid, hidden)?
        } else {
            moe_ffn(r, layer, &xf)?
        };
        for i in 0..hidden {
            h[i] += ffn_out[i];
        }
    }
    kv.n_pos += 1;

    let w_out_norm = g.dequant_name("output_norm.weight")?;
    let hf = rms_norm(&h, &w_out_norm, cfg.rms_eps);
    let logits = matvec_q8_0(d, g, "output.weight", &hf, vocab)?;
    Ok(logits)
}

/// Routed MoE + shared expert for one layer (layer >= leading_dense).
/// Router runs on CPU (cheap: one 256-wide matvec + sigmoid + top-k + norm),
/// then the selected experts' pair-swiglu + down run on the gated Q2_K/Q3_K
/// GPU kernels; the Q8_0 shared expert runs on the Q8_0 matvec kernel.
fn moe_ffn(r: &LagunaDecodeRunner, layer: usize, xf: &[f32]) -> Result<Vec<f32>> {
    let cfg = &r.cfg;
    let g = &r.g;
    let d = &r.d;
    let hidden = cfg.d_model as usize;
    let n_exp = cfg.n_expert as usize;
    let n_used = cfg.n_expert_used as usize;
    let expert_ff = cfg.expert_ff as usize;

    // Router: logits = ffn_gate_inp · xf  [n_expert], + exp_probs_b bias, sigmoid, top-k, norm.
    let router_w = g.dequant_name(&wname(layer, "ffn_gate_inp"))?; // [n_exp * hidden]
    let bias = g
        .dequant_name(&format!("blk.{layer}.exp_probs_b.bias"))
        .unwrap_or_else(|_| vec![0.0; n_exp]);
    // sigmoid gating (expert_gating_func=2). exp_probs_b bias affects SELECTION
    // ranking only; the combine weight is the pre-bias sigmoid, normalized × scale
    // (DeepSeek/GLM convention).
    let mut scores: Vec<(usize, f32, f32)> = (0..n_exp)
        .map(|e| {
            let mut s = 0.0f32;
            for i in 0..hidden {
                s += router_w[e * hidden + i] * xf[i];
            }
            let p = 1.0 / (1.0 + (-s).exp());
            (e, p, p + bias.get(e).copied().unwrap_or(0.0))
        })
        .collect();
    scores.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap());
    scores.truncate(n_used);
    let wsum: f32 = scores.iter().map(|(_, p, _)| *p).sum::<f32>().max(1e-20);
    let selected: Vec<i32> = scores.iter().map(|(e, _, _)| *e as i32).collect();
    let weights: Vec<f32> = scores
        .iter()
        .map(|(_, p, _)| if cfg.expert_weights_norm { p / wsum } else { *p } * cfg.expert_weights_scale)
        .collect();

    // Routed experts (Q2_K layers 1-20 / Q3_K layers 21-47): gate+up SwiGLU → mid, then down.
    let (gate_bytes, gate_ttype, gate_nelem) = g.raw_handle(&wname(layer, "ffn_gate_exps"))?;
    let (up_bytes, _ut, _un) = g.raw_handle(&wname(layer, "ffn_up_exps"))?;
    let (down_bytes, _dt, _dn) = g.raw_handle(&wname(layer, "ffn_down_exps"))?;
    // Per-expert / per-row byte strides from the whole-tensor handle.
    let bs = gate_ttype.block_size();
    let ts = gate_ttype.type_size();
    let per_expert_gate = gate_nelem / n_exp; // = expert_ff * hidden
    let gate_row_bytes = (hidden / bs * ts) as u64; // one output row spans `hidden` inputs
    let gate_expert_bytes = (per_expert_gate / bs * ts) as u64;
    // down: [n_exp, hidden, expert_ff] → row spans expert_ff inputs.
    let down_row_bytes = (expert_ff / bs * ts) as u64;
    let down_expert_bytes = ((hidden * expert_ff) / bs * ts) as u64;

    let mid = moe_pair_swiglu(
        d,
        gate_ttype,
        gate_bytes,
        up_bytes,
        xf,
        &selected,
        &weights,
        cfg,
        n_exp,
        n_used,
        expert_ff,
        hidden,
        gate_expert_bytes,
        gate_row_bytes,
    )?;
    let mut routed = moe_down(
        d,
        gate_ttype,
        down_bytes,
        &selected,
        &mid,
        cfg,
        n_exp,
        n_used,
        expert_ff,
        hidden,
        down_expert_bytes,
        down_row_bytes,
    )?;

    // Shared expert (Q8_0 dense single expert).
    let sh = matvec_q8_0_batch(
        d,
        g,
        &[
            (&wname(layer, "ffn_gate_shexp"), cfg.shared_ff as usize),
            (&wname(layer, "ffn_up_shexp"), cfg.shared_ff as usize),
        ],
        xf,
    )?;
    let sh_gate = &sh[0];
    let sh_up = &sh[1];
    let sh_mid: Vec<f32> = (0..cfg.shared_ff as usize)
        .map(|i| silu(sh_gate[i]) * sh_up[i])
        .collect();
    let sh_out = matvec_q8_0(d, g, &wname(layer, "ffn_down_shexp"), &sh_mid, hidden)?;
    for i in 0..hidden {
        routed[i] += sh_out[i];
    }
    Ok(routed)
}

/// GlmRoutedMoeArgs (96 B) — mirrors the emitted struct byte-for-byte.
#[repr(C)]
#[derive(Clone, Copy)]
struct GlmRoutedMoeArgs {
    in_dim: u32,
    mid_dim: u32,
    out_dim: u32,
    n_total_expert: u32,
    n_expert_used: u32,
    n_tokens: u32,
    mid_token_stride: u32,
    down_type: u32,
    tp_rank: i32,
    tp_world: i32,
    tp_expert_base: i32,
    gate_expert_bytes: u64,
    gate_row_bytes: u64,
    up_expert_bytes: u64,
    up_row_bytes: u64,
    down_expert_bytes: u64,
    down_row_bytes: u64,
}

fn routed_pipeline_name(ttype: GgmlType, pair: bool) -> Result<&'static str> {
    Ok(match (ttype, pair) {
        (GgmlType::Q2_K, true) => "laguna_q2_K_pair_swiglu_f32",
        (GgmlType::Q2_K, false) => "laguna_q2_K_routed_down_f32",
        (GgmlType::Q3_K, true) => "laguna_q3_K_pair_swiglu_f32",
        (GgmlType::Q3_K, false) => "laguna_q3_K_routed_down_f32",
        // Q4_K is what STOCK upstream Laguna GGUFs use (poolside Q4_K_M,
        // bartowski Q4_K_L). Our own Laguna S 2.1 recipe is Q2_K/Q3_K, so these
        // two rows were never added — yet the kernels have shipped in
        // laguna.metal all along and their contracts are in laguna_contracts.rs.
        // The absence read as "the engine cannot do Q4_K experts" when in fact
        // nothing but this lookup was missing.
        (GgmlType::Q4_K, true) => "laguna_q4_K_pair_swiglu_f32",
        (GgmlType::Q4_K, false) => "laguna_q4_K_routed_down_f32",
        // Stock upstream Laguna GGUFs (bartowski Q4_K_L, poolside Q4_K_M) keep
        // gate/up at q4_K but put DOWN at q6_K, so the pair and the down
        // projection legitimately differ in type on the same layer.
        (GgmlType::Q6_K, false) => "laguna_q6_K_routed_down_f32",
        _ => return Err(anyhow!("unsupported routed expert quant {ttype:?}")),
    })
}

#[allow(clippy::too_many_arguments)]
fn moe_pair_swiglu(
    d: &MetalDispatcher,
    ttype: GgmlType,
    gate_bytes: &[u8],
    up_bytes: &[u8],
    xf: &[f32],
    selected: &[i32],
    weights: &[f32],
    _cfg: &LagunaConfig,
    n_exp: usize,
    n_used: usize,
    expert_ff: usize,
    hidden: usize,
    gate_expert_bytes: u64,
    gate_row_bytes: u64,
) -> Result<Vec<f32>> {
    let name = routed_pipeline_name(ttype, true)?;
    let pso = d
        .laguna_pipeline(name)
        .ok_or_else(|| anyhow!("pipeline not loaded: {name}"))?;
    let dev = d.metal_device();
    let gbuf = d.laguna_weight_buf(gate_bytes);
    let ubuf = d.laguna_weight_buf(up_bytes);
    let xbuf = f32_buf(d, xf);
    let sbuf = dev.new_buffer_with_data(
        selected.as_ptr() as *const _,
        (selected.len() * 4) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    let wbuf = f32_buf(d, weights);
    let mid_stride = n_used * expert_ff;
    let midbuf = dev.new_buffer(
        (mid_stride * 4) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    let args = GlmRoutedMoeArgs {
        in_dim: hidden as u32,
        mid_dim: expert_ff as u32,
        out_dim: 0,
        n_total_expert: n_exp as u32,
        n_expert_used: n_used as u32,
        n_tokens: 1,
        mid_token_stride: mid_stride as u32,
        down_type: 0,
        tp_rank: 0,
        tp_world: 0,
        tp_expert_base: 0,
        gate_expert_bytes,
        gate_row_bytes,
        up_expert_bytes: gate_expert_bytes,
        up_row_bytes: gate_row_bytes,
        down_expert_bytes: 0,
        down_row_bytes: 0,
    };
    let q = d.laguna_queue();
    let cb = q.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    enc.set_compute_pipeline_state(&pso);
    enc.set_buffer(0, Some(&gbuf), 0);
    enc.set_buffer(1, Some(&ubuf), 0);
    enc.set_buffer(2, Some(&xbuf), 0);
    enc.set_buffer(3, Some(&sbuf), 0);
    enc.set_buffer(4, Some(&wbuf), 0);
    enc.set_buffer(5, Some(&midbuf), 0);
    enc.set_bytes(
        6,
        std::mem::size_of::<GlmRoutedMoeArgs>() as u64,
        &args as *const _ as *const _,
    );
    // grid: (mid_dim rows / (N_R0*NSG)) × n_expert_used slots × 1 token. Threadgroup 64.
    let rows_per_tg: u64 = if ttype == GgmlType::Q2_K { 8 } else { 4 }; // N_R0(Q2K=4,Q3K=2)*NSG=2
    enc.dispatch_thread_groups(
        MTLSize {
            width: (expert_ff as u64 + rows_per_tg - 1) / rows_per_tg,
            height: n_used as u64,
            depth: 1,
        },
        MTLSize {
            width: 64,
            height: 1,
            depth: 1,
        },
    );
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();
    let slice = unsafe { std::slice::from_raw_parts(midbuf.contents() as *const f32, mid_stride) };
    Ok(slice.to_vec())
}

#[allow(clippy::too_many_arguments)]
fn moe_down(
    d: &MetalDispatcher,
    ttype: GgmlType,
    down_bytes: &[u8],
    selected: &[i32],
    mid: &[f32],
    _cfg: &LagunaConfig,
    n_exp: usize,
    n_used: usize,
    expert_ff: usize,
    hidden: usize,
    down_expert_bytes: u64,
    down_row_bytes: u64,
) -> Result<Vec<f32>> {
    let name = routed_pipeline_name(ttype, false)?;
    let pso = d
        .laguna_pipeline(name)
        .ok_or_else(|| anyhow!("pipeline not loaded: {name}"))?;
    let dev = d.metal_device();
    let dbuf = d.laguna_weight_buf(down_bytes);
    let sbuf = dev.new_buffer_with_data(
        selected.as_ptr() as *const _,
        (selected.len() * 4) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    let midbuf = f32_buf(d, mid);
    let outbuf = dev.new_buffer((hidden * 4) as u64, MTLResourceOptions::StorageModeShared);
    let args = GlmRoutedMoeArgs {
        in_dim: 0,
        mid_dim: expert_ff as u32,
        out_dim: hidden as u32,
        n_total_expert: n_exp as u32,
        n_expert_used: n_used as u32,
        n_tokens: 1,
        mid_token_stride: (n_used * expert_ff) as u32,
        down_type: 0,
        tp_rank: 0,
        tp_world: 0,
        tp_expert_base: 0,
        gate_expert_bytes: 0,
        gate_row_bytes: 0,
        up_expert_bytes: 0,
        up_row_bytes: 0,
        down_expert_bytes,
        down_row_bytes,
    };
    let q = d.laguna_queue();
    let cb = q.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    enc.set_compute_pipeline_state(&pso);
    enc.set_buffer(0, Some(&dbuf), 0);
    enc.set_buffer(1, Some(&sbuf), 0);
    enc.set_buffer(2, Some(&midbuf), 0);
    enc.set_buffer(3, Some(&outbuf), 0);
    enc.set_bytes(
        4,
        std::mem::size_of::<GlmRoutedMoeArgs>() as u64,
        &args as *const _ as *const _,
    );
    let rows_per_tg: u64 = if ttype == GgmlType::Q2_K { 8 } else { 4 };
    enc.dispatch_thread_groups(
        MTLSize {
            width: (hidden as u64 + rows_per_tg - 1) / rows_per_tg,
            height: 1,
            depth: 1,
        },
        MTLSize {
            width: 64,
            height: 1,
            depth: 1,
        },
    );
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();
    let slice = unsafe { std::slice::from_raw_parts(outbuf.contents() as *const f32, hidden) };
    Ok(slice.to_vec())
}
