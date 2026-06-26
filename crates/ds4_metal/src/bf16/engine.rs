//! Metal GPU engine for transformer inference — GPU-resident version.
//!
//! All compute stays on GPU: no CPU readback in the decode loop.
//! Embedding, RoPE, KV cache update, and argmax all run as GPU kernels.

use metal::{
    Buffer as MTLBuffer, CompileOptions, ComputePipelineState, Device, MTLResourceOptions, MTLSize,
};
use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Instant;

use super::model::{ModelConfig, WeightStore};

// ── f32 → f16 conversion (IEEE 754) ────────────────────────────────────────

fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = (bits >> 16) & 0x8000;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007FFFFF;
    if exp == 255 {
        // Inf/NaN
        return (sign | 0x7C00 | if frac != 0 { 0x0200 } else { 0 }) as u16;
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return (sign | 0x7C00) as u16; // overflow → Inf
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign as u16; // underflow → zero
        }
        let m = (frac | 0x00800000) >> (1 - new_exp);
        return (sign | (m >> 13)) as u16;
    }
    (sign | ((new_exp as u32) << 10) | (frac >> 13)) as u16
}

// ── Metal Engine ────────────────────────────────────────────────────────────

struct Gpu {
    device: Device,
    queue: metal::CommandQueue,
    // existing kernels
    pso_rms_norm: ComputePipelineState,
    pso_silu: ComputePipelineState,
    pso_elem_mul: ComputePipelineState,
    pso_elem_add: ComputePipelineState,
    pso_matmul_t: ComputePipelineState,
    pso_matmul_t_bias: ComputePipelineState,
    pso_attn_gqa: ComputePipelineState,
    // new GPU-resident kernels
    pso_embedding: ComputePipelineState,
    pso_rope_single: ComputePipelineState,
    pso_copy_row: ComputePipelineState,
    pso_argmax_last: ComputePipelineState,
    pso_attn_decode: ComputePipelineState,
    pso_silu_mul: ComputePipelineState,
    // f16 weight kernels — decode (cooperative reduction, one TG per output)
    pso_matvec_f16: ComputePipelineState,
    pso_matvec_f16_bias: ComputePipelineState,
    // f16 weight kernels — prefill (flat dispatch, one thread per output element)
    pso_matmul_f16: ComputePipelineState,
    pso_matmul_f16_bias: ComputePipelineState,
    // GPU RoPE + KV cache update (eliminates CPU sync in decode loop)
    pso_rope_decode: ComputePipelineState,
    pso_kv_cache_update: ComputePipelineState,
    // Fused gate+up+silu_mul (3 dispatches → 1, halves activation reads)
    pso_gate_up_silu: ComputePipelineState,
    // Cooperative f32 matvec (for LM head with shared embedding weights)
    pso_matvec_f32: ComputePipelineState,
    // Cooperative f16 matvec + residual add (fuses 2 dispatches into 1)
    pso_matvec_f16_add: ComputePipelineState,
    // Fused K+V projection (2 dispatches → 1)
    pso_matvec_f16_kv_bias: ComputePipelineState,
    // Fused Q+K RoPE (2 dispatches → 1)
    pso_rope_decode_qk: ComputePipelineState,
    // Fused K+V cache update (2 dispatches → 1)
    pso_kv_cache_update_kv: ComputePipelineState,
    // Prefill kernels (batched, all-GPU)
    pso_rope_prefill: ComputePipelineState,
    pso_kv_cache_update_prefill: ComputePipelineState,
    pso_attn_prefill: ComputePipelineState,
    // Fused prefill kernels (multiple dispatches → 1)
    pso_matmul_f16_kv_bias_prefill: ComputePipelineState,
    pso_rope_prefill_qk: ComputePipelineState,
    pso_kv_cache_update_prefill_kv: ComputePipelineState,
    pso_matmul_f16_add_prefill: ComputePipelineState,
    pso_matmul_f16_gate_up_silu: ComputePipelineState,
}

unsafe impl Send for Gpu {}
unsafe impl Sync for Gpu {}

impl Gpu {
    fn new() -> anyhow::Result<Self> {
        let device = Device::system_default().ok_or_else(|| anyhow::anyhow!("No Metal device"))?;
        let queue = device.new_command_queue();

        // Kernel templates embedded at build time (concatenated into one library,
        // same fixed order the standalone engine's sorted dir-read produced).
        const TEMPLATES: &[&str] = &[
            include_str!("templates/attention_decode.metal"),
            include_str!("templates/fused_gate_up.metal"),
            include_str!("templates/inference_kernels.metal"),
            include_str!("templates/matmul_transposed.metal"),
            include_str!("templates/matvec_f16.metal"),
            include_str!("templates/matvec_f16_add.metal"),
            include_str!("templates/matvec_f16_kv.metal"),
            include_str!("templates/matvec_f32.metal"),
            include_str!("templates/prefill_fused.metal"),
            include_str!("templates/rms_norm.metal"),
            include_str!("templates/rope_decode.metal"),
            include_str!("templates/rope_prefill.metal"),
            include_str!("templates/silu.metal"),
        ];
        let source = TEMPLATES.join("\n");

        let opts = CompileOptions::new();
        let lib = device
            .new_library_with_source(&source, &opts)
            .map_err(|e| anyhow::anyhow!("Metal compile failed: {e}"))?;

        let make_pso = |name: &str| -> anyhow::Result<ComputePipelineState> {
            let func = lib
                .get_function(name, None)
                .map_err(|e| anyhow::anyhow!("Kernel '{name}' not found: {e}"))?;
            device
                .new_compute_pipeline_state_with_function(&func)
                .map_err(|e| anyhow::anyhow!("PSO '{name}' failed: {e}"))
        };

        Ok(Gpu {
            pso_rms_norm: make_pso("rms_norm")?,
            pso_silu: make_pso("silu")?,
            pso_elem_mul: make_pso("elementwise_mul")?,
            pso_elem_add: make_pso("elementwise_add")?,
            pso_matmul_t: make_pso("matmul_transposed")?,
            pso_matmul_t_bias: make_pso("matmul_transposed_bias")?,
            pso_attn_gqa: make_pso("attention_gqa")?,
            pso_embedding: make_pso("embedding")?,
            pso_rope_single: make_pso("rope_single")?,
            pso_copy_row: make_pso("copy_row")?,
            pso_argmax_last: make_pso("argmax_last")?,
            pso_attn_decode: make_pso("attention_decode")?,
            pso_silu_mul: make_pso("silu_mul")?,
            pso_matvec_f16: make_pso("matvec_f16")?,
            pso_matvec_f16_bias: make_pso("matvec_f16_bias")?,
            pso_matmul_f16: make_pso("matmul_f16")?,
            pso_matmul_f16_bias: make_pso("matmul_f16_bias")?,
            pso_rope_decode: make_pso("rope_decode")?,
            pso_kv_cache_update: make_pso("kv_cache_update")?,
            pso_gate_up_silu: make_pso("matvec_f16_gate_up_silu")?,
            pso_matvec_f32: make_pso("matvec_f32")?,
            pso_matvec_f16_add: make_pso("matvec_f16_add")?,
            pso_matvec_f16_kv_bias: make_pso("matvec_f16_kv_bias")?,
            pso_rope_decode_qk: make_pso("rope_decode_qk")?,
            pso_kv_cache_update_kv: make_pso("kv_cache_update_kv")?,
            pso_rope_prefill: make_pso("rope_prefill")?,
            pso_kv_cache_update_prefill: make_pso("kv_cache_update_prefill")?,
            pso_attn_prefill: make_pso("attention_prefill")?,
            pso_matmul_f16_kv_bias_prefill: make_pso("matmul_f16_kv_bias")?,
            pso_rope_prefill_qk: make_pso("rope_prefill_qk")?,
            pso_kv_cache_update_prefill_kv: make_pso("kv_cache_update_prefill_kv")?,
            pso_matmul_f16_add_prefill: make_pso("matmul_f16_add")?,
            pso_matmul_f16_gate_up_silu: make_pso("matmul_f16_gate_up_silu")?,
            device,
            queue,
        })
    }

    fn buf_f32(&self, data: &[f32]) -> MTLBuffer {
        self.device.new_buffer_with_data(
            data.as_ptr() as *const _,
            (data.len() * 4) as u64,
            MTLResourceOptions::StorageModeShared,
        )
    }

    /// Convert f32 data to f16 and upload. Halves GPU memory and bandwidth.
    fn buf_f16(&self, data: &[f32]) -> MTLBuffer {
        let f16_data: Vec<u16> = data.iter().map(|&v| f32_to_f16(v)).collect();
        self.device.new_buffer_with_data(
            f16_data.as_ptr() as *const _,
            (f16_data.len() * 2) as u64,
            MTLResourceOptions::StorageModeShared,
        )
    }

    /// Upload raw bf16 data directly — no conversion, just memcpy.
    fn buf_bf16(&self, data: &[u16]) -> MTLBuffer {
        self.device.new_buffer_with_data(
            data.as_ptr() as *const _,
            (data.len() * 2) as u64,
            MTLResourceOptions::StorageModeShared,
        )
    }

    fn buf_u32(&self, v: u32) -> MTLBuffer {
        let d = [v];
        self.device.new_buffer_with_data(
            d.as_ptr() as *const _,
            4,
            MTLResourceOptions::StorageModeShared,
        )
    }

    fn buf_u32_arr(&self, data: &[u32]) -> MTLBuffer {
        self.device.new_buffer_with_data(
            data.as_ptr() as *const _,
            (data.len() * 4) as u64,
            MTLResourceOptions::StorageModeShared,
        )
    }

    fn buf_f32_scalar(&self, v: f32) -> MTLBuffer {
        let d = [v];
        self.device.new_buffer_with_data(
            d.as_ptr() as *const _,
            4,
            MTLResourceOptions::StorageModeShared,
        )
    }

    fn empty(&self, n_floats: usize) -> MTLBuffer {
        self.device
            .new_buffer((n_floats * 4) as u64, MTLResourceOptions::StorageModeShared)
    }

    /// Single dispatch with its own command buffer (for isolated ops)
    fn dispatch(
        &self,
        pso: &ComputePipelineState,
        bufs: &[&MTLBuffer],
        groups: usize,
        threads: usize,
    ) {
        let cb = self.queue.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        enc.set_compute_pipeline_state(pso);
        for (i, buf) in bufs.iter().enumerate() {
            enc.set_buffer(i as u64, Some(buf), 0);
        }
        let tpg = threads.min(pso.max_total_threads_per_threadgroup() as usize);
        enc.dispatch_thread_groups(
            MTLSize {
                width: groups as u64,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: tpg as u64,
                height: 1,
                depth: 1,
            },
        );
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();
    }

    fn dispatch_flat(&self, pso: &ComputePipelineState, bufs: &[&MTLBuffer], total: usize) {
        let groups = (total + 255) / 256;
        self.dispatch(pso, bufs, groups, 256);
    }

    /// Batched dispatch: multiple kernels in one command buffer
    fn dispatch_batch(&self, ops: &[(&ComputePipelineState, &[&MTLBuffer], usize, usize)]) {
        let cb = self.queue.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        for &(pso, bufs, groups, threads) in ops {
            Self::encode(&enc, pso, bufs, groups, threads);
        }
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();
    }

    /// Encode a single dispatch into an existing encoder (no sync)
    fn encode(
        enc: &metal::ComputeCommandEncoderRef,
        pso: &ComputePipelineState,
        bufs: &[&MTLBuffer],
        groups: usize,
        threads: usize,
    ) {
        enc.set_compute_pipeline_state(pso);
        for (i, buf) in bufs.iter().enumerate() {
            enc.set_buffer(i as u64, Some(buf), 0);
        }
        let tpg = threads.min(pso.max_total_threads_per_threadgroup() as usize);
        enc.dispatch_thread_groups(
            MTLSize {
                width: groups as u64,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: tpg as u64,
                height: 1,
                depth: 1,
            },
        );
    }

    fn encode_flat(
        enc: &metal::ComputeCommandEncoderRef,
        pso: &ComputePipelineState,
        bufs: &[&MTLBuffer],
        total: usize,
    ) {
        Self::encode(enc, pso, bufs, (total + 255) / 256, 256);
    }

    fn read_f32(buf: &MTLBuffer, n: usize) -> &[f32] {
        unsafe { std::slice::from_raw_parts(buf.contents() as *const f32, n) }
    }

    fn read_u32(buf: &MTLBuffer) -> u32 {
        unsafe { *(buf.contents() as *const u32) }
    }

    fn write_f32(buf: &MTLBuffer, offset: usize, data: &[f32]) {
        unsafe {
            let dst = (buf.contents() as *mut f32).add(offset);
            std::ptr::copy_nonoverlapping(data.as_ptr(), dst, data.len());
        }
    }

    fn write_u32(buf: &MTLBuffer, v: u32) {
        unsafe {
            *(buf.contents() as *mut u32) = v;
        }
    }
}

// ── GPU Weight Cache ────────────────────────────────────────────────────────

struct GpuWeights {
    bufs: HashMap<String, MTLBuffer>,
}

impl GpuWeights {
    fn load_all(gpu: &Gpu, weights: &WeightStore, config: &ModelConfig) -> anyhow::Result<Self> {
        let mut bufs = HashMap::new();

        // f32 upload for embeddings, norms, biases
        let mut load_f32 = |name: &str| -> anyhow::Result<()> {
            let data = weights.get(name)?;
            bufs.insert(name.to_string(), gpu.buf_f32(data));
            Ok(())
        };

        load_f32("model.embed_tokens.weight")?;
        load_f32("model.norm.weight")?;

        for l in 0..config.num_hidden_layers {
            let p = format!("model.layers.{l}");
            load_f32(&format!("{p}.input_layernorm.weight"))?;
            let _ = load_f32(&format!("{p}.post_attention_layernorm.weight"));
            let _ = load_f32(&format!("{p}.self_attn.q_proj.bias"));
            let _ = load_f32(&format!("{p}.self_attn.k_proj.bias"));
            let _ = load_f32(&format!("{p}.self_attn.v_proj.bias"));
            eprint!("\r  loading layer {}/{}", l + 1, config.num_hidden_layers);
        }
        eprintln!();

        // bf16 upload for weight matrices — direct memcpy, no conversion
        for l in 0..config.num_hidden_layers {
            let p = format!("model.layers.{l}");
            let names = [
                format!("{p}.self_attn.q_proj.weight"),
                format!("{p}.self_attn.k_proj.weight"),
                format!("{p}.self_attn.v_proj.weight"),
                format!("{p}.self_attn.o_proj.weight"),
                format!("{p}.mlp.gate_proj.weight"),
                format!("{p}.mlp.up_proj.weight"),
                format!("{p}.mlp.down_proj.weight"),
            ];
            for name in &names {
                if let Ok(data) = weights.get_bf16(name) {
                    bufs.insert(name.clone(), gpu.buf_bf16(data));
                }
            }
        }

        // bf16 copy of embedding weights for LM head
        let embed_bf16 = weights.get_bf16("model.embed_tokens.weight")?;
        bufs.insert("lm_head.weight.bf16".to_string(), gpu.buf_bf16(embed_bf16));

        Ok(GpuWeights { bufs })
    }

    fn get(&self, name: &str) -> &MTLBuffer {
        &self.bufs[name]
    }
}

// ── Transformer ─────────────────────────────────────────────────────────────

/// Pre-allocated buffers for single-token decode (reused across tokens)
struct DecodeBufs {
    hidden: MTLBuffer,   // (d,)
    norm: MTLBuffer,     // (d,)
    q_out: MTLBuffer,    // (nh * dh,)
    k_out: MTLBuffer,    // (nkv * dh,)
    v_out: MTLBuffer,    // (nkv * dh,)
    attn_out: MTLBuffer, // (nh * dh,)
    o_out: MTLBuffer,    // (d,)
    add1: MTLBuffer,     // (d,)
    norm2: MTLBuffer,    // (d,)
    gate: MTLBuffer,     // (inter,)
    up: MTLBuffer,       // (inter,)
    silu: MTLBuffer,     // (inter,)
    mul: MTLBuffer,      // (inter,)
    mlp_out: MTLBuffer,  // (d,)
    add2: MTLBuffer,     // (d,)
    fn_buf: MTLBuffer,   // (d,) final norm
    logits: MTLBuffer,   // (vocab,)
    result: MTLBuffer,   // (1,) argmax output
    // Constant param buffers
    m_one: MTLBuffer,
    sd_buf: MTLBuffer,    // d as u32
    nhd_buf: MTLBuffer,   // nh*dh as u32
    d_out_buf: MTLBuffer, // d as u32
    inter_buf: MTLBuffer, // inter as u32
    si_buf: MTLBuffer,    // inter as u32
    k_dim_buf: MTLBuffer, // d as u32
    nqd: MTLBuffer,       // nh*dh as u32
    nkd: MTLBuffer,       // nkv*dh as u32
    ms_buf: MTLBuffer,    // max_seq as u32
    seq1_buf: MTLBuffer,  // 1 as u32
    vocab_buf: MTLBuffer, // vocab as u32
    // Dynamic per-token params (written via CPU, no allocation)
    pos_buf: MTLBuffer,    // current position as u32
    seqlen_buf: MTLBuffer, // pos+1 as u32
    // RoPE params
    nh_rope: MTLBuffer,    // num_heads for Q rope
    nkv_rope: MTLBuffer,   // num_kv_heads for K rope
    dh_rope: MTLBuffer,    // head_dim for rope
    theta_rope: MTLBuffer, // rope theta as f32
}

/// Pre-resolved per-layer weight references (avoids HashMap lookup + format! per token)
struct LayerWeights<'a> {
    ln_w: &'a MTLBuffer,
    ln2_w: &'a MTLBuffer,
    q_w: &'a MTLBuffer,
    q_b: &'a MTLBuffer,
    k_w: &'a MTLBuffer,
    k_b: &'a MTLBuffer,
    v_w: &'a MTLBuffer,
    v_b: &'a MTLBuffer,
    o_w: &'a MTLBuffer,
    gate_w: &'a MTLBuffer,
    up_w: &'a MTLBuffer,
    down_w: &'a MTLBuffer,
}

struct Transformer<'a> {
    config: &'a ModelConfig,
    gpu: &'a Gpu,
    w: &'a GpuWeights,
    max_seq: usize,
    kv_cache_k: Vec<MTLBuffer>,
    kv_cache_v: Vec<MTLBuffer>,
    cache_len: usize,
    param_bufs: ParamBufs,
    decode_bufs: DecodeBufs,
    layer_weights: Vec<LayerWeights<'a>>,
}

struct ParamBufs {
    d: MTLBuffer,
    eps: MTLBuffer,
    nh: MTLBuffer,
    nkv: MTLBuffer,
    dh: MTLBuffer,
    causal_1: MTLBuffer,
    dim_buf: MTLBuffer,   // head_dim for rope
    theta_buf: MTLBuffer, // rope theta
}

impl<'a> Transformer<'a> {
    fn new(config: &'a ModelConfig, gpu: &'a Gpu, w: &'a GpuWeights, max_seq: usize) -> Self {
        let max_seq = max_seq.max(1);
        let n_layers = config.num_hidden_layers;
        let n_kv = config.num_key_value_heads;
        let dh = config.head_dim();

        let kv_cache_k: Vec<_> = (0..n_layers)
            .map(|_| gpu.empty(n_kv * max_seq * dh))
            .collect();
        let kv_cache_v: Vec<_> = (0..n_layers)
            .map(|_| gpu.empty(n_kv * max_seq * dh))
            .collect();

        let param_bufs = ParamBufs {
            d: gpu.buf_u32(config.hidden_size as u32),
            eps: gpu.buf_f32_scalar(config.rms_norm_eps as f32),
            nh: gpu.buf_u32(config.num_attention_heads as u32),
            nkv: gpu.buf_u32(config.num_key_value_heads as u32),
            dh: gpu.buf_u32(dh as u32),
            causal_1: gpu.buf_u32(1),
            dim_buf: gpu.buf_u32(dh as u32),
            theta_buf: gpu.buf_f32_scalar(config.rope_theta as f32),
        };

        let d = config.hidden_size;
        let nh = config.num_attention_heads;
        let inter = config.intermediate_size;

        let decode_bufs = DecodeBufs {
            hidden: gpu.empty(d),
            norm: gpu.empty(d),
            q_out: gpu.empty(nh * dh),
            k_out: gpu.empty(n_kv * dh),
            v_out: gpu.empty(n_kv * dh),
            attn_out: gpu.empty(nh * dh),
            o_out: gpu.empty(d),
            add1: gpu.empty(d),
            norm2: gpu.empty(d),
            gate: gpu.empty(inter),
            up: gpu.empty(inter),
            silu: gpu.empty(inter),
            mul: gpu.empty(inter),
            mlp_out: gpu.empty(d),
            add2: gpu.empty(d),
            fn_buf: gpu.empty(d),
            logits: gpu.empty(config.vocab_size),
            result: gpu.empty(1),
            m_one: gpu.buf_u32(1),
            sd_buf: gpu.buf_u32(d as u32),
            nhd_buf: gpu.buf_u32((nh * dh) as u32),
            d_out_buf: gpu.buf_u32(d as u32),
            inter_buf: gpu.buf_u32(inter as u32),
            si_buf: gpu.buf_u32(inter as u32),
            k_dim_buf: gpu.buf_u32(d as u32),
            nqd: gpu.buf_u32((nh * dh) as u32),
            nkd: gpu.buf_u32((n_kv * dh) as u32),
            ms_buf: gpu.buf_u32(max_seq as u32),
            seq1_buf: gpu.buf_u32(1),
            vocab_buf: gpu.buf_u32(config.vocab_size as u32),
            pos_buf: gpu.buf_u32(0),    // updated each token
            seqlen_buf: gpu.buf_u32(1), // updated each token
            nh_rope: gpu.buf_u32(nh as u32),
            nkv_rope: gpu.buf_u32(n_kv as u32),
            dh_rope: gpu.buf_u32(dh as u32),
            theta_rope: gpu.buf_f32_scalar(config.rope_theta as f32),
        };

        let layer_weights: Vec<LayerWeights<'a>> = (0..config.num_hidden_layers)
            .map(|l| {
                let p = format!("model.layers.{l}");
                LayerWeights {
                    ln_w: w.get(&format!("{p}.input_layernorm.weight")),
                    ln2_w: w.get(&format!("{p}.post_attention_layernorm.weight")),
                    q_w: w.get(&format!("{p}.self_attn.q_proj.weight")),
                    q_b: w.get(&format!("{p}.self_attn.q_proj.bias")),
                    k_w: w.get(&format!("{p}.self_attn.k_proj.weight")),
                    k_b: w.get(&format!("{p}.self_attn.k_proj.bias")),
                    v_w: w.get(&format!("{p}.self_attn.v_proj.weight")),
                    v_b: w.get(&format!("{p}.self_attn.v_proj.bias")),
                    o_w: w.get(&format!("{p}.self_attn.o_proj.weight")),
                    gate_w: w.get(&format!("{p}.mlp.gate_proj.weight")),
                    up_w: w.get(&format!("{p}.mlp.up_proj.weight")),
                    down_w: w.get(&format!("{p}.mlp.down_proj.weight")),
                }
            })
            .collect();

        Transformer {
            config,
            gpu,
            w,
            max_seq,
            kv_cache_k,
            kv_cache_v,
            cache_len: 0,
            param_bufs,
            decode_bufs,
            layer_weights,
        }
    }

    /// Decode a single token — ALL GPU, ONE command buffer for all 28 layers.
    /// Eliminates ~143 waitUntilCompleted() calls → just 1.
    fn forward_one(&mut self, token: u32) -> anyhow::Result<u32> {
        let d = self.config.hidden_size;
        let nh = self.config.num_attention_heads;
        let nkv = self.config.num_key_value_heads;
        let dh = self.config.head_dim();
        let inter = self.config.intermediate_size;
        let pos = self.cache_len;
        let db = &self.decode_bufs;

        // Update dynamic per-token params (CPU write to pre-allocated buffers, no alloc)
        Gpu::write_u32(&db.pos_buf, pos as u32);
        Gpu::write_u32(&db.seqlen_buf, (pos + 1) as u32);

        let token_buf = self.gpu.buf_u32_arr(&[token]);

        let encode = |enc: &metal::ComputeCommandEncoderRef,
                      pso: &ComputePipelineState,
                      bufs: &[&MTLBuffer],
                      groups: usize,
                      threads: usize| {
            enc.set_compute_pipeline_state(pso);
            for (i, buf) in bufs.iter().enumerate() {
                enc.set_buffer(i as u64, Some(buf), 0);
            }
            let tpg = threads.min(pso.max_total_threads_per_threadgroup() as usize);
            enc.dispatch_thread_groups(
                MTLSize {
                    width: groups as u64,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: tpg as u64,
                    height: 1,
                    depth: 1,
                },
            );
        };

        // === ONE command buffer for embedding + 28 layers + final norm + LM head ===
        let cb = self.gpu.queue.new_command_buffer();
        let enc = cb.new_compute_command_encoder();

        let encode = |enc: &metal::ComputeCommandEncoderRef,
                      pso: &ComputePipelineState,
                      bufs: &[&MTLBuffer],
                      groups: usize,
                      threads: usize| {
            enc.set_compute_pipeline_state(pso);
            for (i, buf) in bufs.iter().enumerate() {
                enc.set_buffer(i as u64, Some(buf), 0);
            }
            let tpg = threads.min(pso.max_total_threads_per_threadgroup() as usize);
            enc.dispatch_thread_groups(
                MTLSize {
                    width: groups as u64,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: tpg as u64,
                    height: 1,
                    depth: 1,
                },
            );
        };

        // 1. Embedding lookup
        encode(
            &enc,
            &self.gpu.pso_embedding,
            &[
                self.w.get("model.embed_tokens.weight"),
                &token_buf,
                &db.hidden,
                &db.sd_buf,
            ],
            (d + 255) / 256,
            256,
        );

        // 2. All transformer layers — fully on GPU
        for layer in 0..self.config.num_hidden_layers {
            let lw = &self.layer_weights[layer];
            let h_in = if layer == 0 { &db.hidden } else { &db.add2 };

            // RMS Norm
            encode(
                &enc,
                &self.gpu.pso_rms_norm,
                &[
                    h_in,
                    lw.ln_w,
                    &db.norm,
                    &self.param_bufs.d,
                    &self.param_bufs.eps,
                ],
                1,
                256,
            );

            // Q projection (f16 cooperative matvec with bias)
            encode(
                &enc,
                &self.gpu.pso_matvec_f16_bias,
                &[
                    &db.norm,
                    lw.q_w,
                    &db.q_out,
                    lw.q_b,
                    &db.m_one,
                    &db.k_dim_buf,
                    &db.nqd,
                ],
                nh * dh,
                256,
            );
            // Fused K+V projection (2 dispatches → 1)
            encode(
                &enc,
                &self.gpu.pso_matvec_f16_kv_bias,
                &[
                    &db.norm,
                    lw.k_w,
                    lw.v_w,
                    &db.k_out,
                    &db.v_out,
                    lw.k_b,
                    lw.v_b,
                    &db.k_dim_buf,
                    &db.nkd,
                ],
                nkv * dh * 2,
                256,
            );

            // Fused Q+K RoPE (2 dispatches → 1)
            let total_rope_pairs = nh * (dh / 2) + nkv * (dh / 2);
            encode(
                &enc,
                &self.gpu.pso_rope_decode_qk,
                &[
                    &db.q_out,
                    &db.k_out,
                    &db.nh_rope,
                    &db.nkv_rope,
                    &db.dh_rope,
                    &db.pos_buf,
                    &db.theta_rope,
                ],
                (total_rope_pairs + 255) / 256,
                256,
            );

            // Fused K+V cache update (2 dispatches → 1)
            encode(
                &enc,
                &self.gpu.pso_kv_cache_update_kv,
                &[
                    &db.k_out,
                    &db.v_out,
                    &self.kv_cache_k[layer],
                    &self.kv_cache_v[layer],
                    &db.nkv_rope,
                    &db.ms_buf,
                    &db.dh_rope,
                    &db.pos_buf,
                ],
                (nkv * dh * 2 + 255) / 256,
                256,
            );

            // Attention decode
            encode(
                &enc,
                &self.gpu.pso_attn_decode,
                &[
                    &db.q_out,
                    &self.kv_cache_k[layer],
                    &self.kv_cache_v[layer],
                    &db.attn_out,
                    &db.seqlen_buf,
                    &db.ms_buf,
                    &self.param_bufs.dh,
                    &self.param_bufs.nh,
                    &self.param_bufs.nkv,
                ],
                nh,
                256,
            );

            // Fused O projection + residual add (saves 1 dispatch + 1 buffer round-trip)
            encode(
                &enc,
                &self.gpu.pso_matvec_f16_add,
                &[
                    &db.attn_out,
                    lw.o_w,
                    &db.add1,
                    h_in,
                    &db.m_one,
                    &db.nhd_buf,
                    &db.d_out_buf,
                ],
                d,
                256,
            );

            // Post-attention RMS Norm
            encode(
                &enc,
                &self.gpu.pso_rms_norm,
                &[
                    &db.add1,
                    lw.ln2_w,
                    &db.norm2,
                    &self.param_bufs.d,
                    &self.param_bufs.eps,
                ],
                1,
                256,
            );

            // Fused gate+up+silu: 3 dispatches → 1, halves activation bandwidth
            encode(
                &enc,
                &self.gpu.pso_gate_up_silu,
                &[
                    &db.norm2,
                    lw.gate_w,
                    lw.up_w,
                    &db.mul,
                    &db.sd_buf,
                    &db.inter_buf,
                ],
                inter,
                256,
            );

            // Fused down projection + residual add (saves 1 dispatch + 1 buffer round-trip)
            encode(
                &enc,
                &self.gpu.pso_matvec_f16_add,
                &[
                    &db.mul,
                    lw.down_w,
                    &db.add2,
                    &db.add1,
                    &db.m_one,
                    &db.inter_buf,
                    &db.d_out_buf,
                ],
                d,
                256,
            );
        }

        // 3. Final RMS Norm + LM head (no argmax — CPU will do sampling)
        let final_w = self.w.get("model.norm.weight");
        encode(
            &enc,
            &self.gpu.pso_rms_norm,
            &[
                &db.add2,
                final_w,
                &db.fn_buf,
                &self.param_bufs.d,
                &self.param_bufs.eps,
            ],
            1,
            256,
        );
        let lm_w = self.w.get("lm_head.weight.bf16");
        encode(
            &enc,
            &self.gpu.pso_matvec_f16,
            &[
                &db.fn_buf,
                lm_w,
                &db.logits,
                &db.m_one,
                &db.sd_buf,
                &db.vocab_buf,
            ],
            self.config.vocab_size,
            256,
        );

        // === ONE wait for everything ===
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();

        self.cache_len += 1;
        Ok(0) // Caller uses sample_with_penalty() to read logits and pick token
    }

    /// Prefill multiple tokens — uses fused batch operations
    /// 11 dispatches/layer (down from 17), single command buffer for all.
    fn forward(&mut self, tokens: &[u32]) -> anyhow::Result<Vec<f32>> {
        let s = tokens.len();
        let d = self.config.hidden_size;
        let nh = self.config.num_attention_heads;
        let nkv = self.config.num_key_value_heads;
        let dh = self.config.head_dim();
        let inter = self.config.intermediate_size;
        let theta = self.config.rope_theta as f32;
        let start_pos = self.cache_len;

        // 1. Embedding lookup (GPU)
        let token_buf = self.gpu.buf_u32_arr(tokens);
        let embed_out = self.gpu.empty(s * d);
        let dim_buf = self.gpu.buf_u32(d as u32);
        self.gpu.dispatch_flat(
            &self.gpu.pso_embedding,
            &[
                self.w.get("model.embed_tokens.weight"),
                &token_buf,
                &embed_out,
                &dim_buf,
            ],
            s * d,
        );

        let m_buf = self.gpu.buf_u32(s as u32);

        let mut h_buf = embed_out;

        // Pre-allocate reusable param buffers
        let s_buf = self.gpu.buf_u32(s as u32);
        let sp_buf = self.gpu.buf_u32(start_pos as u32);
        let nh_buf = self.gpu.buf_u32(nh as u32);
        let nkv_buf2 = self.gpu.buf_u32(nkv as u32);
        let dh_buf = self.gpu.buf_u32(dh as u32);
        let theta_buf = self.gpu.buf_f32_scalar(theta);
        let ms_buf = self.gpu.buf_u32(self.max_seq as u32);
        let cl_buf = self.gpu.buf_u32(self.cache_len as u32);
        let k_dim_buf = self.gpu.buf_u32(d as u32);
        let nqd = self.gpu.buf_u32((nh * dh) as u32);
        let nkd = self.gpu.buf_u32((nkv * dh) as u32);
        let nhd_buf = self.gpu.buf_u32((nh * dh) as u32);
        let d_out_buf = self.gpu.buf_u32(d as u32);
        let inter_buf = self.gpu.buf_u32(inter as u32);
        let sd_buf = self.gpu.buf_u32((s * d) as u32);

        // === ONE command buffer for all 28 layers + final norm + LM head ===
        let cb = self.gpu.queue.new_command_buffer();
        let enc = cb.new_compute_command_encoder();

        // 2. Transformer layers
        for layer in 0..self.config.num_hidden_layers {
            let prefix = format!("model.layers.{layer}");

            // 2a. RMS Norm
            let ln_w = self.w.get(&format!("{prefix}.input_layernorm.weight"));
            let norm_buf = self.gpu.empty(s * d);
            Gpu::encode(
                &enc,
                &self.gpu.pso_rms_norm,
                &[
                    &h_buf,
                    ln_w,
                    &norm_buf,
                    &self.param_bufs.d,
                    &self.param_bufs.eps,
                ],
                s,
                256,
            );

            // 2b. Q projection (separate — different output dim)
            let q_w = self.w.get(&format!("{prefix}.self_attn.q_proj.weight"));
            let q_b = self.w.get(&format!("{prefix}.self_attn.q_proj.bias"));
            let q_out = self.gpu.empty(s * nh * dh);
            Gpu::encode_flat(
                &enc,
                &self.gpu.pso_matmul_f16_bias,
                &[&norm_buf, q_w, &q_out, q_b, &m_buf, &k_dim_buf, &nqd],
                s * nh * dh,
            );

            // 2c. FUSED K+V projection (2 dispatches → 1)
            let k_w = self.w.get(&format!("{prefix}.self_attn.k_proj.weight"));
            let k_b = self.w.get(&format!("{prefix}.self_attn.k_proj.bias"));
            let v_w = self.w.get(&format!("{prefix}.self_attn.v_proj.weight"));
            let v_b = self.w.get(&format!("{prefix}.self_attn.v_proj.bias"));
            let k_out = self.gpu.empty(s * nkv * dh);
            let v_out = self.gpu.empty(s * nkv * dh);
            Gpu::encode_flat(
                &enc,
                &self.gpu.pso_matmul_f16_kv_bias_prefill,
                &[
                    &norm_buf, k_w, v_w, &k_out, &v_out, k_b, v_b, &m_buf, &k_dim_buf, &nkd,
                ],
                s * nkv * dh * 2,
            );

            // 2d. FUSED Q+K RoPE (2 dispatches → 1)
            let q_rope_total = s * nh * (dh / 2);
            let k_rope_total = s * nkv * (dh / 2);
            Gpu::encode_flat(
                &enc,
                &self.gpu.pso_rope_prefill_qk,
                &[
                    &q_out, &k_out, &s_buf, &nh_buf, &nkv_buf2, &dh_buf, &sp_buf, &theta_buf,
                ],
                q_rope_total + k_rope_total,
            );

            // 2e. FUSED K+V cache update (2 dispatches → 1)
            let kv_total = s * nkv * dh;
            Gpu::encode_flat(
                &enc,
                &self.gpu.pso_kv_cache_update_prefill_kv,
                &[
                    &k_out,
                    &v_out,
                    &self.kv_cache_k[layer],
                    &self.kv_cache_v[layer],
                    &nkv_buf2,
                    &ms_buf,
                    &dh_buf,
                    &cl_buf,
                    &s_buf,
                ],
                kv_total * 2,
            );

            // 2f. Attention
            let attn_buf = self.gpu.empty(s * nh * dh);
            Gpu::encode(
                &enc,
                &self.gpu.pso_attn_prefill,
                &[
                    &q_out,
                    &self.kv_cache_k[layer],
                    &self.kv_cache_v[layer],
                    &attn_buf,
                    &s_buf,
                    &cl_buf,
                    &ms_buf,
                    &dh_buf,
                    &nh_buf,
                    &nkv_buf2,
                ],
                s * nh,
                256,
            );

            // 2g. FUSED O-projection + residual add (2 dispatches → 1)
            let add_buf = self.gpu.empty(s * d);
            Gpu::encode_flat(
                &enc,
                &self.gpu.pso_matmul_f16_add_prefill,
                &[
                    &attn_buf,
                    self.w.get(&format!("{prefix}.self_attn.o_proj.weight")),
                    &add_buf,
                    &h_buf,
                    &m_buf,
                    &nhd_buf,
                    &d_out_buf,
                ],
                s * d,
            );

            // 2h. Post-attention RMS Norm
            let ln2_w = self
                .w
                .get(&format!("{prefix}.post_attention_layernorm.weight"));
            let norm2_buf = self.gpu.empty(s * d);
            Gpu::encode(
                &enc,
                &self.gpu.pso_rms_norm,
                &[
                    &add_buf,
                    ln2_w,
                    &norm2_buf,
                    &self.param_bufs.d,
                    &self.param_bufs.eps,
                ],
                s,
                256,
            );

            // 2i. FUSED gate+up+silu_mul (3 dispatches → 1)
            let gate_w = self.w.get(&format!("{prefix}.mlp.gate_proj.weight"));
            let up_w = self.w.get(&format!("{prefix}.mlp.up_proj.weight"));
            let mul_buf = self.gpu.empty(s * inter);
            Gpu::encode_flat(
                &enc,
                &self.gpu.pso_matmul_f16_gate_up_silu,
                &[
                    &norm2_buf, gate_w, up_w, &mul_buf, &m_buf, &dim_buf, &inter_buf,
                ],
                s * inter,
            );

            // 2j. FUSED down-projection + residual add (2 dispatches → 1)
            let down_w = self.w.get(&format!("{prefix}.mlp.down_proj.weight"));
            let add2_buf = self.gpu.empty(s * d);
            Gpu::encode_flat(
                &enc,
                &self.gpu.pso_matmul_f16_add_prefill,
                &[
                    &mul_buf, down_w, &add2_buf, &add_buf, &m_buf, &inter_buf, &d_out_buf,
                ],
                s * d,
            );

            h_buf = add2_buf;

            if layer % 7 == 0 || layer == self.config.num_hidden_layers - 1 {
                eprint!("\r  layer {}/{}", layer + 1, self.config.num_hidden_layers);
            }
        }
        eprintln!();

        // 3. Final RMS Norm
        let final_w = self.w.get("model.norm.weight");
        let fn_buf = self.gpu.empty(s * d);
        Gpu::encode(
            &enc,
            &self.gpu.pso_rms_norm,
            &[
                &h_buf,
                final_w,
                &fn_buf,
                &self.param_bufs.d,
                &self.param_bufs.eps,
            ],
            s,
            256,
        );

        // 4. LM head
        let lm_w = self.w.get("model.embed_tokens.weight");
        let logits_buf = self.gpu.empty(s * self.config.vocab_size);
        let k_buf = self.gpu.buf_u32(d as u32);
        let v_buf = self.gpu.buf_u32(self.config.vocab_size as u32);
        Gpu::encode_flat(
            &enc,
            &self.gpu.pso_matmul_t,
            &[&fn_buf, lm_w, &logits_buf, &m_buf, &k_buf, &v_buf],
            s * self.config.vocab_size,
        );

        // === ONE wait for entire prefill ===
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();

        let logits = Gpu::read_f32(&logits_buf, s * self.config.vocab_size).to_vec();

        self.cache_len += s;
        Ok(logits)
    }

    fn argmax_last_row(&self, logits: &[f32]) -> u32 {
        let v = self.config.vocab_size;
        let last_row = &logits[logits.len() - v..];
        let (idx, _) = last_row
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
            .unwrap();
        idx as u32
    }

    /// Read logits from GPU, apply repetition penalty, return best token
    fn sample_with_penalty(&self, generated: &[u32], rep_penalty: f32) -> u32 {
        let v = self.config.vocab_size;
        let db = &self.decode_bufs;
        let mut logits = Gpu::read_f32(&db.logits, v).to_vec();

        // Apply repetition penalty to recently generated tokens
        for &tok in generated.iter().rev().take(64) {
            let idx = tok as usize;
            if idx < v {
                if logits[idx] > 0.0 {
                    logits[idx] /= rep_penalty;
                } else {
                    logits[idx] *= rep_penalty;
                }
            }
        }

        let (idx, _) = logits
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
            .unwrap();
        idx as u32
    }
}

// ─────────────────────────── server-facing session ───────────────────────────
// Wraps the bf16 `Transformer` in the same open → new → prefill → step → logits →
// pos shape the server's `AnyRunner`/`generate_*` uses for the gguf engines, so a
// safetensors model rides the exact same generation loop. Lives in this module so
// it can touch the private `Gpu`/`GpuWeights`/`Transformer` internals directly.

use std::path::Path;

/// Long-lived bf16 safetensors model handle: config + Metal pipelines + GPU-
/// resident weights. Mirrors `QwenDecodeRunner`. `!Send` (owns Metal state).
pub struct Bf16DecodeRunner {
    config: ModelConfig,
    gpu: Gpu,
    weights: GpuWeights,
    max_seq: usize,
}

impl Bf16DecodeRunner {
    /// Open a safetensors model directory (`config.json` + `*.safetensors`).
    /// `ctx` sizes the per-layer KV cache (max positions).
    pub fn open(dir: &Path, ctx: u32) -> anyhow::Result<Self> {
        let config = ModelConfig::load(dir)?;
        let gpu = Gpu::new()?;
        let store = WeightStore::load(dir)?;
        let weights = GpuWeights::load_all(&gpu, &store, &config)?;
        Ok(Self {
            config,
            gpu,
            weights,
            max_seq: ctx.max(1) as usize,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.config.vocab_size
    }
}

/// Per-request bf16 decode state. Mirrors `QwenDecodeSession`.
pub struct Bf16DecodeSession<'r> {
    tx: Transformer<'r>,
    logits: Vec<f32>,
}

impl<'r> Bf16DecodeSession<'r> {
    pub fn new(r: &'r Bf16DecodeRunner) -> Self {
        Self {
            tx: Transformer::new(&r.config, &r.gpu, &r.weights, r.max_seq),
            logits: Vec::new(),
        }
    }

    /// Prefill the prompt (one batched forward over all tokens); `logits()` is the
    /// next-token distribution afterward.
    pub fn prefill(&mut self, prompt_tokens: &[i32]) -> anyhow::Result<()> {
        if prompt_tokens.is_empty() {
            return Ok(());
        }
        let toks: Vec<u32> = prompt_tokens.iter().map(|&t| t as u32).collect();
        let all = self.tx.forward(&toks)?; // [s * vocab], per-position logits
        let v = self.tx.config.vocab_size;
        self.logits = all[all.len() - v..].to_vec();
        Ok(())
    }

    /// Advance one token; updates `logits()`.
    pub fn step(&mut self, token: i32) -> anyhow::Result<()> {
        self.tx.forward_one(token as u32)?;
        let v = self.tx.config.vocab_size;
        self.logits = Gpu::read_f32(&self.tx.decode_bufs.logits, v).to_vec();
        Ok(())
    }

    pub fn logits(&self) -> &[f32] {
        &self.logits
    }

    pub fn pos(&self) -> u32 {
        self.tx.cache_len as u32
    }
}
