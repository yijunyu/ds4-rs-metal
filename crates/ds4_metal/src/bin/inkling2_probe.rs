//! Probe the Inkling-2 loader (campaign milestone M1) and the reference graph
//! (M2/M3): the full-pass forward and the one-token-at-a-time session.
//!
//! Print the shape, vocabulary, and tensor totals the loader accepts, and
//! refuses a partial shard set. `--forward` runs the full-pass graph over the
//! given token ids; `--session` runs the same graph one token at a time with
//! the KV cache and convolution histories, and can greedily decode further.
//! `--metal-dequant` runs the IQ2_XXS dequantisation as a Metal kernel and
//! `--metal-matvec` runs the fused gate/up matvec over one expert; both are
//! checked against `ds4_engine::glm5_stream` CPU oracles.
//!
//! usage: inkling2_probe <model-dir | shard.gguf> [--expect-bytes N]
//!        [--meta PREFIX] [--forward --tokens ID[,ID...]]
//!        [--session --tokens ID[,ID...] [--steps N]]
//!        [--metal-dequant [--layer N --expert N]] [--metal-matvec [--layer N --expert N]] \\
//!        [--top N] [--logits-out PATH]
//! exit 0 = opened; 2 = refused (the message says why).

use std::path::{Path, PathBuf};
use std::process::ExitCode;

/// The IQ2_XXS block dequantisation as a Metal kernel: one thread per output
/// element, the 256-entry grid and 128-entry signs as constant buffers, and the
/// f16 scale decoded by bit construction so both sides compute the same value.
const DEQUANT_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

static inline float f16_to_f32(ushort bits) {
    uint sign = (bits >> 15) & 1u;
    uint exp = (bits >> 10) & 0x1fu;
    uint mant = bits & 0x3ffu;
    uint f32bits;
    if (exp == 0u) {
        f32bits = (mant == 0u) ? (sign << 31) : ((sign << 31) | (103u << 23) | (mant << 13));
    } else if (exp == 31u) {
        f32bits = (sign << 31) | (255u << 23) | (mant << 13);
    } else {
        f32bits = (sign << 31) | ((exp - 15u + 127u) << 23) | (mant << 13);
    }
    return as_type<float>(f32bits);
}

kernel void dequant_iq2xxs(device const uchar* q [[buffer(0)]],
                           device float* out [[buffer(1)]],
                           constant ulong* grid [[buffer(2)]],
                           constant uchar* ksigns [[buffer(3)]],
                           constant uint& n [[buffer(4)]],
                           uint gid [[thread_position_in_grid]]) {
    if (gid >= n) {
        return;
    }
    uint blk = gid >> 8;
    uint i = gid & 255u;
    uint ib32 = i >> 5;
    uint k = (i >> 3) & 3u;
    uint ii = i & 7u;
    device const uchar* b = q + blk * 66u;
    ushort h = (ushort)b[0] | ((ushort)b[1] << 8);
    float d = f16_to_f32(h);
    uint base = 2u + 8u * ib32;
    uint aux_g = (uint)b[base] | ((uint)b[base + 1] << 8) | ((uint)b[base + 2] << 16) | ((uint)b[base + 3] << 24);
    uint aux_s = (uint)b[base + 4] | ((uint)b[base + 5] << 8) | ((uint)b[base + 6] << 16) | ((uint)b[base + 7] << 24);
    uint idx = (aux_g >> (8u * k)) & 255u;
    ulong g = grid[idx];
    uchar gb = (uchar)((g >> (8u * ii)) & 255u);
    uchar signs = ksigns[(aux_s >> (7u * k)) & 127u];
    float s = (signs & (1u << ii)) ? -1.0f : 1.0f;
    float dl = d * (0.5f + float(aux_s >> 28)) * 0.25f;
    out[gid] = dl * float((int8_t)gb) * s;
}
"#;

fn metal_dequant_run(
    model: &ds4_metal::inkling2::InklingModel,
    layer: usize,
    expert: usize,
) -> anyhow::Result<()> {
    use anyhow::{anyhow, ensure};
    let s = model.shape();
    ensure!(
        layer < s.n_layer as usize,
        "layer {layer} outside 0..{}",
        s.n_layer
    );
    ensure!(
        expert < s.n_expert as usize,
        "expert {expert} outside 0..{}",
        s.n_expert
    );
    let name = format!("blk.{layer}.ffn_gate_up_exps.weight");
    let (bytes, tt, n) = model
        .shards()
        .raw_expert(&name, expert, s.n_expert as usize)?;
    ensure!(
        matches!(tt, ds4_engine::gguf::GgmlType::IQ2_XXS),
        "{name} expert {expert} is {tt:?}, not IQ2_XXS; this kernel ports IQ2_XXS only"
    );
    ensure!(
        bytes.len() % 66 == 0,
        "{name}: {} B is not a whole IQ2_XXS block",
        bytes.len()
    );
    let blocks = bytes.len() / 66;
    let elems = blocks * 256;
    ensure!(elems == n, "{name}: {blocks} blocks x 256 = {elems} != {n}");

    let t0 = std::time::Instant::now();
    let cpu = ds4_engine::glm5_stream::dequant_iq2_xxs(bytes);
    let cpu_s = t0.elapsed().as_secs_f64();
    ensure!(
        cpu.len() == elems,
        "cpu dequant length {} != {elems}",
        cpu.len()
    );

    let device = metal::Device::system_default().ok_or_else(|| anyhow!("no Metal device"))?;
    let (grid, ksigns) = ds4_engine::glm5_stream::iq2xxs_tables();
    let options = metal::CompileOptions::new();
    let lib = device
        .new_library_with_source(DEQUANT_MSL, &options)
        .map_err(|e| anyhow!("MSL compile failed: {e}"))?;
    let func = lib
        .get_function("dequant_iq2xxs", None)
        .map_err(|e| anyhow!("dequant_iq2xxs lookup failed: {e}"))?;
    let pso = device
        .new_compute_pipeline_state_with_function(&func)
        .map_err(|e| anyhow!("pipeline build failed: {e}"))?;

    let shared = metal::MTLResourceOptions::StorageModeShared;
    let q_buf = unsafe {
        device.new_buffer_with_data(bytes.as_ptr() as *const _, bytes.len() as u64, shared)
    };
    let out_buf = device.new_buffer(
        (elems * std::mem::size_of::<f32>()) as u64,
        shared,
    );
    let grid_buf = unsafe {
        device.new_buffer_with_data(
            grid.as_ptr() as *const _,
            (grid.len() * std::mem::size_of::<u64>()) as u64,
            shared,
        )
    };
    let ksigns_buf = unsafe {
        device.new_buffer_with_data(ksigns.as_ptr() as *const _, ksigns.len() as u64, shared)
    };
    let n_elems = elems as u32;

    let queue = device.new_command_queue();
    let cmd = queue.new_command_buffer();
    let enc = cmd.new_compute_command_encoder();
    enc.set_compute_pipeline_state(&pso);
    enc.set_buffer(0, Some(&q_buf), 0);
    enc.set_buffer(1, Some(&out_buf), 0);
    enc.set_buffer(2, Some(&grid_buf), 0);
    enc.set_buffer(3, Some(&ksigns_buf), 0);
    enc.set_bytes(
        4,
        std::mem::size_of::<u32>() as u64,
        &n_elems as *const u32 as *const _,
    );
    let tg: u64 = 256;
    let groups = (elems as u64 + tg - 1) / tg;
    enc.dispatch_thread_groups(
        metal::MTLSize::new(groups, 1, 1),
        metal::MTLSize::new(tg, 1, 1),
    );
    enc.end_encoding();
    let t0 = std::time::Instant::now();
    cmd.commit();
    cmd.wait_until_completed();
    let gpu_s = t0.elapsed().as_secs_f64();

    let out = unsafe { std::slice::from_raw_parts(out_buf.contents() as *const f32, elems) };
    let mut max = 0.0f32;
    let mut at = 0usize;
    for (i, (a, b)) in cpu.iter().zip(out.iter()).enumerate() {
        let diff = (a - b).abs();
        if diff > max {
            max = diff;
            at = i;
        }
    }
    println!("metal      {name} expert {expert}: {blocks} blocks, {elems} values, type {tt:?}");
    println!(
        "diff       max|gpu-cpu| {max:.3e} (first at {at}; cpu {cpu_s:.3} s, gpu {gpu_s:.3} s)"
    );
    ensure!(max <= 1e-6, "max |diff| {max:.3e} > 1e-6; the port is wrong");
    Ok(())
}

const MATVEC_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

static inline float f16_to_f32(ushort bits) {
    uint sign = (bits >> 15) & 1u;
    uint exp = (bits >> 10) & 0x1fu;
    uint mant = bits & 0x3ffu;
    uint f32bits;
    if (exp == 0u) {
        f32bits = (mant == 0u) ? (sign << 31) : ((sign << 31) | (103u << 23) | (mant << 13));
    } else if (exp == 31u) {
        f32bits = (sign << 31) | (255u << 23) | (mant << 13);
    } else {
        f32bits = (sign << 31) | ((exp - 15u + 127u) << 23) | (mant << 13);
    }
    return as_type<float>(f32bits);
}

kernel void expert_matvec_iq2xxs(device const uchar* w [[buffer(0)]],
                                 constant float* x [[buffer(1)]],
                                 constant ulong* grid [[buffer(2)]],
                                 constant uchar* ksigns [[buffer(3)]],
                                 device float* out [[buffer(4)]],
                                 constant uint& rows [[buffer(5)]],
                                 constant uint& blocks_per_row [[buffer(6)]],
                                 uint gid [[thread_position_in_grid]]) {
    if (gid >= rows) {
        return;
    }
    device const uchar* rw = w + (ulong)gid * (ulong)blocks_per_row * 66ul;
    float acc = 0.0f;
    for (uint b = 0; b < blocks_per_row; ++b) {
        device const uchar* blk = rw + (ulong)b * 66ul;
        ushort h = (ushort)blk[0] | ((ushort)blk[1] << 8);
        float d = f16_to_f32(h);
        for (uint ib32 = 0; ib32 < 8; ++ib32) {
            uint base = 2u + 8u * ib32;
            uint aux_g = (uint)blk[base] | ((uint)blk[base + 1] << 8) | ((uint)blk[base + 2] << 16) | ((uint)blk[base + 3] << 24);
            uint aux_s = (uint)blk[base + 4] | ((uint)blk[base + 5] << 8) | ((uint)blk[base + 6] << 16) | ((uint)blk[base + 7] << 24);
            float dl = d * (0.5f + float(aux_s >> 28)) * 0.25f;
            for (uint k = 0; k < 4; ++k) {
                uint idx = (aux_g >> (8u * k)) & 255u;
                ulong g = grid[idx];
                uchar signs = ksigns[(aux_s >> (7u * k)) & 127u];
                uint vbase = b * 256u + ib32 * 32u + k * 8u;
                for (uint ii = 0; ii < 8; ++ii) {
                    uchar gb = (uchar)((g >> (8u * ii)) & 255u);
                    float s = (signs & (1u << ii)) ? -1.0f : 1.0f;
                    acc += dl * float((int8_t)gb) * s * x[vbase + ii];
                }
            }
        }
    }
    out[gid] = acc;
}
"#;

fn metal_matvec_run(
    model: &ds4_metal::inkling2::InklingModel,
    layer: usize,
    expert: usize,
) -> anyhow::Result<()> {
    use anyhow::{anyhow, ensure};
    let s = model.shape();
    ensure!(
        layer < s.n_layer as usize,
        "layer {layer} outside 0..{}",
        s.n_layer
    );
    ensure!(
        expert < s.n_expert as usize,
        "expert {expert} outside 0..{}",
        s.n_expert
    );
    let name = format!("blk.{layer}.ffn_gate_up_exps.weight");
    let (bytes, tt, n) = model
        .shards()
        .raw_expert(&name, expert, s.n_expert as usize)?;
    ensure!(
        matches!(tt, ds4_engine::gguf::GgmlType::IQ2_XXS),
        "{name} expert {expert} is {tt:?}, not IQ2_XXS; this kernel ports IQ2_XXS only"
    );
    let d = s.d_embd as usize;
    let rows = 2 * s.d_expert_ff as usize;
    let bpr = d / 256;
    ensure!(
        d % 256 == 0 && rows * bpr * 66 == bytes.len(),
        "{name}: d {d}, rows {rows}, {} B is not rows x {bpr} blocks x 66",
        bytes.len()
    );
    ensure!(n == rows * d, "{name}: {n} values != {rows} x {d}");
    let x: Vec<f32> = (0..d).map(|i| (i as f32 * 0.017).sin()).collect();

    let t0 = std::time::Instant::now();
    let deq = ds4_engine::glm5_stream::dequant_iq2_xxs(bytes);
    ensure!(
        deq.len() == rows * d,
        "cpu dequant length {} != {}",
        deq.len(),
        rows * d
    );
    let mut cpu = vec![0.0f32; rows];
    for (r, slot) in cpu.iter_mut().enumerate() {
        let row = &deq[r * d..(r + 1) * d];
        let mut acc = 0.0f32;
        for i in 0..d {
            acc += row[i] * x[i];
        }
        *slot = acc;
    }
    let cpu_s = t0.elapsed().as_secs_f64();

    let device = metal::Device::system_default().ok_or_else(|| anyhow!("no Metal device"))?;
    let (grid, ksigns) = ds4_engine::glm5_stream::iq2xxs_tables();
    let options = metal::CompileOptions::new();
    let lib = device
        .new_library_with_source(MATVEC_MSL, &options)
        .map_err(|e| anyhow!("MSL compile failed: {e}"))?;
    let func = lib
        .get_function("expert_matvec_iq2xxs", None)
        .map_err(|e| anyhow!("expert_matvec_iq2xxs lookup failed: {e}"))?;
    let pso = device
        .new_compute_pipeline_state_with_function(&func)
        .map_err(|e| anyhow!("pipeline build failed: {e}"))?;

    let shared = metal::MTLResourceOptions::StorageModeShared;
    let w_buf = unsafe {
        device.new_buffer_with_data(bytes.as_ptr() as *const _, bytes.len() as u64, shared)
    };
    let x_buf = unsafe {
        device.new_buffer_with_data(
            x.as_ptr() as *const _,
            (d * std::mem::size_of::<f32>()) as u64,
            shared,
        )
    };
    let out_buf = device.new_buffer((rows * std::mem::size_of::<f32>()) as u64, shared);
    let grid_buf = unsafe {
        device.new_buffer_with_data(
            grid.as_ptr() as *const _,
            (grid.len() * std::mem::size_of::<u64>()) as u64,
            shared,
        )
    };
    let ksigns_buf = unsafe {
        device.new_buffer_with_data(ksigns.as_ptr() as *const _, ksigns.len() as u64, shared)
    };
    let rows_u32 = rows as u32;
    let bpr_u32 = bpr as u32;

    let queue = device.new_command_queue();
    let cmd = queue.new_command_buffer();
    let enc = cmd.new_compute_command_encoder();
    enc.set_compute_pipeline_state(&pso);
    enc.set_buffer(0, Some(&w_buf), 0);
    enc.set_buffer(1, Some(&x_buf), 0);
    enc.set_buffer(2, Some(&grid_buf), 0);
    enc.set_buffer(3, Some(&ksigns_buf), 0);
    enc.set_buffer(4, Some(&out_buf), 0);
    enc.set_bytes(5, 4, &rows_u32 as *const u32 as *const _);
    enc.set_bytes(6, 4, &bpr_u32 as *const u32 as *const _);
    let tg: u64 = 256;
    let groups = (rows as u64 + tg - 1) / tg;
    enc.dispatch_thread_groups(
        metal::MTLSize::new(groups, 1, 1),
        metal::MTLSize::new(tg, 1, 1),
    );
    enc.end_encoding();
    let t0 = std::time::Instant::now();
    cmd.commit();
    cmd.wait_until_completed();
    let gpu_s = t0.elapsed().as_secs_f64();

    let out = unsafe { std::slice::from_raw_parts(out_buf.contents() as *const f32, rows) };
    let mut max = 0.0f32;
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&a, &b) in cpu.iter().zip(out.iter()) {
        max = max.max((a - b).abs());
        dot += (a as f64) * (b as f64);
        na += (a as f64) * (a as f64);
        nb += (b as f64) * (b as f64);
    }
    let cosine = dot / (na.sqrt() * nb.sqrt());
    println!("matvec     {name} expert {expert}: {rows} rows x {d}, type {tt:?}");
    println!(
        "diff       max|gpu-cpu| {max:.3e}, cosine {cosine:.9} (cpu {cpu_s:.3} s, gpu {gpu_s:.3} s)"
    );
    ensure!(
        max <= 1e-3 && cosine >= 0.999999,
        "max |diff| {max:.3e} or cosine {cosine:.9} outside the port's bands"
    );
    Ok(())
}

fn usage() -> ExitCode {
    eprintln!(
        "usage: inkling2_probe <model-dir | shard.gguf> [--expect-bytes N] [--meta PREFIX] \
         [--forward --tokens ID[,ID...]] [--session --tokens ID[,ID...] [--steps N]] \
         [--metal-dequant [--layer N --expert N]] [--metal-matvec [--layer N --expert N]] \\
//!        [--top N] [--logits-out PATH]"
    );
    ExitCode::from(2)
}

fn main() -> ExitCode {
    let mut path: Option<PathBuf> = None;
    let mut expect_bytes: Option<u64> = None;
    let mut meta_prefix: Option<String> = None;
    let mut forward = false;
    let mut session = false;
    let mut steps: usize = 0;
    let mut expert_cache: usize = 8;
    let mut metal_dequant = false;
    let mut metal_matvec = false;
    let mut layer: usize = 0;
    let mut expert: usize = 0;
    let mut tokens: Option<Vec<u32>> = None;
    let mut top: usize = 5;
    let mut logits_out: Option<PathBuf> = None;
    let mut expert_trace_out: Option<PathBuf> = None;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--forward" => forward = true,
            "--session" => session = true,
            "--steps" => match args.next().and_then(|v| v.parse::<usize>().ok()) {
                Some(n) => steps = n,
                None => {
                    eprintln!("--steps needs a count");
                    return usage();
                }
            },
            "--expert-cache" => match args.next().and_then(|v| v.parse::<usize>().ok()) {
                Some(n) => expert_cache = n,
                None => {
                    eprintln!("--expert-cache needs a slot count");
                    return usage();
                }
            },
            "--metal-dequant" => metal_dequant = true,
            "--metal-matvec" => metal_matvec = true,
            "--layer" => match args.next().and_then(|v| v.parse::<usize>().ok()) {
                Some(n) => layer = n,
                None => {
                    eprintln!("--layer needs a number");
                    return usage();
                }
            },
            "--expert" => match args.next().and_then(|v| v.parse::<usize>().ok()) {
                Some(n) => expert = n,
                None => {
                    eprintln!("--expert needs a number");
                    return usage();
                }
            },
            "--tokens" => match args.next() {
                Some(list) => match list
                    .split(',')
                    .map(|v| v.trim().parse::<u32>())
                    .collect::<Result<Vec<u32>, _>>()
                {
                    Ok(v) if !v.is_empty() => tokens = Some(v),
                    _ => {
                        eprintln!("--tokens needs a comma-separated list of token ids");
                        return usage();
                    }
                },
                None => {
                    eprintln!("--tokens needs a comma-separated list of token ids");
                    return usage();
                }
            },
            "--top" => match args.next().and_then(|v| v.parse::<usize>().ok()) {
                Some(n) => top = n,
                None => {
                    eprintln!("--top needs a count");
                    return usage();
                }
            },
            "--logits-out" => match args.next() {
                Some(p) => logits_out = Some(PathBuf::from(p)),
                None => {
                    eprintln!("--logits-out needs a path");
                    return usage();
                }
            },
            "--expert-trace" => match args.next() {
                Some(p) => expert_trace_out = Some(PathBuf::from(p)),
                None => {
                    eprintln!("--expert-trace needs a path");
                    return usage();
                }
            },
            "--expect-bytes" => match args.next().and_then(|v| v.parse::<u64>().ok()) {
                Some(n) => expect_bytes = Some(n),
                None => {
                    eprintln!("--expect-bytes needs a byte count");
                    return usage();
                }
            },
            "--meta" => match args.next() {
                Some(p) => meta_prefix = Some(p),
                None => {
                    eprintln!("--meta needs a key prefix");
                    return usage();
                }
            },
            "-h" | "--help" => {
                println!("{}", usage_text());
                return ExitCode::SUCCESS;
            }
            other if other.starts_with('-') => {
                eprintln!("unknown flag {other}");
                return usage();
            }
            other if path.is_none() => path = Some(PathBuf::from(other)),
            other => {
                eprintln!("unexpected argument {other}");
                return usage();
            }
        }
    }
    let Some(path) = path else {
        return usage();
    };
    if forward && session {
        eprintln!("--forward and --session are exclusive");
        return usage();
    }
    if steps > 0 && !session {
        eprintln!("--steps needs --session");
        return usage();
    }
    if expert_trace_out.is_some() && !session {
        eprintln!("--expert-trace needs --session");
        return usage();
    }

    let model = match ds4_metal::inkling2::InklingModel::open(&path) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("refused: {e:#}");
            return ExitCode::from(2);
        }
    };
    if let Some(want) = expect_bytes {
        if model.shard_bytes() != want {
            eprintln!(
                "refused: shard bytes {} != expected {want}",
                model.shard_bytes()
            );
            return ExitCode::from(2);
        }
    }

    let s = model.shape();
    println!("model      {}", path.display());
    println!("arch       {}", ds4_metal::inkling2::ARCH);
    println!(
        "shards     {} ({} B)",
        model.shards().paths().len(),
        model.shard_bytes()
    );
    println!(
        "layers     {} ({} sliding-window, {} global)",
        s.n_layer,
        s.n_swa_layers(),
        s.n_global_layers()
    );
    println!(
        "experts    {} routed, {} used per token, expert ffn {}",
        s.n_expert, s.n_expert_used, s.d_expert_ff
    );
    println!(
        "expertread {} B per token at zero cache hits",
        expert_bytes_per_token(&model, s.n_expert_used as u64)
    );
    println!(
        "attention  {}-head / {}-kv at {}x{}, window {}",
        s.n_head, s.n_head_kv, s.key_len, s.value_len, s.sliding_window
    );
    println!(
        "hidden     embedding {}, ffn {}, rms eps {:e}",
        s.d_embd, s.d_ff, s.rms_eps
    );
    println!(
        "vocab      {} ids, lm-head width {} ({} reserved)",
        model.vocab().n_vocab(),
        s.vocab_size,
        s.vocab_size as i64 - s.unpadded_vocab_size as i64
    );
    println!("tensors    {}", model.n_tensors());
    if let Some(prefix) = meta_prefix {
        let g = model.shards().meta_gguf();
        let mut rows: Vec<&(String, ds4_engine::gguf::MetaValue)> =
            g.meta.iter().filter(|(k, _)| k.starts_with(&prefix)).collect();
        rows.sort_by(|a, b| a.0.cmp(&b.0));
        for (k, v) in rows {
            println!("meta       {k} = {v:?}");
        }
    }
    if metal_dequant {
        if let Err(e) = metal_dequant_run(&model, layer, expert) {
            eprintln!("metal dequant failed: {e:#}");
            return ExitCode::from(2);
        }
        if !metal_matvec {
            return ExitCode::SUCCESS;
        }
    }
    if metal_matvec {
        if let Err(e) = metal_matvec_run(&model, layer, expert) {
            eprintln!("metal matvec failed: {e:#}");
            return ExitCode::from(2);
        }
        return ExitCode::SUCCESS;
    }
    if forward {
        let Some(ids) = tokens.as_ref() else {
            eprintln!("--forward needs --tokens");
            return usage();
        };
        let fw = ds4_metal::inkling2_forward::InklingRef::new(&model);
        let t0 = std::time::Instant::now();
        let logits = match fw.forward(ids) {
            Ok(l) => l,
            Err(e) => {
                eprintln!("forward failed: {e:#}");
                return ExitCode::from(1);
            }
        };
        let dt = t0.elapsed();
        println!(
            "forward    {} token(s), {:.3} s, {} B of weights touched",
            ids.len(),
            dt.as_secs_f64(),
            fw.bytes_read()
        );
        print_top(&logits, top);
        if let Some(p) = &logits_out {
            if let Err(e) = save_logits(p, &logits) {
                eprintln!("{e}");
                return ExitCode::from(1);
            }
        }
    }
    if session {
        let Some(ids) = tokens.as_ref() else {
            eprintln!("--session needs --tokens");
            return usage();
        };
        let fw = ds4_metal::inkling2_forward::InklingRef::new(&model);
        let mut sess = fw.session();
        sess.set_expert_cache(expert_cache);
        let mut last: Vec<f32> = Vec::new();
        let mut prev_bytes = 0u64;
        for (i, &t) in ids.iter().enumerate() {
            let t0 = std::time::Instant::now();
            last = match sess.decode(t) {
                Ok(l) => l,
                Err(e) => {
                    eprintln!("session prefill failed: {e:#}");
                    return ExitCode::from(1);
                }
            };
            let dt = t0.elapsed();
            let bytes = sess.bytes_read();
            println!(
                "prefill    {i}: token {t}, argmax {}, {:.3} s, {} B (+{})",
                argmax(&last),
                dt.as_secs_f64(),
                bytes,
                bytes - prev_bytes
            );
            prev_bytes = bytes;
        }
        for step in 0..steps {
            let next = argmax(&last) as u32;
            let t0 = std::time::Instant::now();
            last = match sess.decode(next) {
                Ok(l) => l,
                Err(e) => {
                    eprintln!("session decode failed: {e:#}");
                    return ExitCode::from(1);
                }
            };
            let dt = t0.elapsed();
            let bytes = sess.bytes_read();
            println!(
                "decode     {step}: token {next}, argmax {}, {:.3} s, {} B (+{})",
                argmax(&last),
                dt.as_secs_f64(),
                bytes,
                bytes - prev_bytes
            );
            prev_bytes = bytes;
        }
        println!(
            "session    {} prefill + {} decode, pos {}",
            ids.len(),
            steps,
            sess.pos()
        );
        print_top(&last, top);
        if let Some(p) = &logits_out {
            if let Err(e) = save_logits(p, &last) {
                eprintln!("{e}");
                return ExitCode::from(1);
            }
        }
        if let Some(p) = &expert_trace_out {
            if let Err(e) = write_trace(p, sess.expert_trace()) {
                eprintln!("{e}");
                return ExitCode::from(1);
            }
        }
    }
    println!("ok");
    ExitCode::SUCCESS
}

fn argmax(v: &[f32]) -> usize {
    let mut best = 0usize;
    for i in 1..v.len() {
        if v[i] > v[best] {
            best = i;
        }
    }
    best
}

fn print_top(logits: &[f32], top: usize) {
    if logits.is_empty() {
        return;
    }
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|&a, &b| {
        logits[b]
            .partial_cmp(&logits[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    println!("token      {}", order[0]);
    for (rank, &i) in order.iter().take(top).enumerate() {
        println!("top        {rank}: id {i}, logit {:.6}", logits[i]);
    }
}

fn save_logits(p: &Path, logits: &[f32]) -> Result<(), String> {
    use std::io::Write;
    let mut f = std::fs::File::create(p).map_err(|e| format!("creating {}: {e}", p.display()))?;
    let bytes: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
    f.write_all(&bytes)
        .map_err(|e| format!("writing {}: {e}", p.display()))?;
    println!("logits     {} floats -> {}", logits.len(), p.display());
    Ok(())
}

/// `pos layer id...`, one line per layer per token, in decode order.
fn write_trace(p: &Path, trace: &[(usize, usize, Vec<usize>)]) -> Result<(), String> {
    use std::io::Write;
    let mut f = std::fs::File::create(p).map_err(|e| format!("creating {}: {e}", p.display()))?;
    for (pos, il, ids) in trace {
        write!(f, "{pos} {il}").map_err(|e| format!("writing {}: {e}", p.display()))?;
        for id in ids {
            write!(f, " {id}").map_err(|e| format!("writing {}: {e}", p.display()))?;
        }
        writeln!(f).map_err(|e| format!("writing {}: {e}", p.display()))?;
    }
    println!("trace      {} rows -> {}", trace.len(), p.display());
    Ok(())
}

/// The expert bytes one token reads at zero cache hits: `used` experts per
/// layer, gate/up plus down, with each layer's own quantisation.
fn expert_bytes_per_token(model: &ds4_metal::inkling2::InklingModel, used: u64) -> u64 {
    let mut total = 0u64;
    for il in 0..model.shape().n_layer as usize {
        for suffix in ["ffn_gate_up_exps.weight", "ffn_down_exps.weight"] {
            let name = format!("blk.{il}.{suffix}");
            if let Some(h) = model.shards().handle(&name) {
                let ne = h.dims.get(2).copied().unwrap_or(1).max(1);
                total += (h.byte_size / ne) * used;
            }
        }
    }
    total
}

fn usage_text() -> String {
    "inkling2_probe <model-dir | shard.gguf> [--expect-bytes N]\n\
     \n\
     Resolves a split GGUF set, reads the `inkling2.*` shape, builds the\n\
     vocabulary from shard 0, and checks every tensor the shape requires.\n\
     Prints the totals and exits 0; a partial or malformed set exits 2.\n\
     --forward runs the full-pass graph over --tokens; --session runs it one\n\
     token at a time and decodes --steps greedy tokens. No GPU is touched."
        .to_string()
}
