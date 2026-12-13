//! Round 35's correctness gate for the split attention kernel, with no model
//! and no 88 GB server: run `attn_decode` and the
//! `attn_decode_split` + `attn_decode_merge` pair over the same random inputs
//! and compare. The pair is exact against the single kernel in exact
//! arithmetic, so the only expected difference is f32 reassociation; a real
//! error in the log-sum-exp merge shows up here, before any KPI run.
//!
//! `cargo run --release -p ds4_metal --bin attn_split_check -- [n_vis] [nsplit]`

use anyhow::{anyhow, Result};
use ds4_metal::inkling2_msl::MATVEC_MSL;
use metal::{Device, MTLResourceOptions, MTLSize};

const N_HEAD: usize = 48;
const N_KV: usize = 8;
const HD: usize = 128;
const N_REL: usize = 64;
const EXTENT: usize = 128;

/// A cheap deterministic generator: the comparison must be reproducible across
/// runs, and a seeded LCG beats pulling a dependency in for it.
fn lcg(state: &mut u64) -> f32 {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    // [-1, 1). An earlier version dropped the factor of two and generated
    // [-1, 0) only, which made max|out| the same extreme element at every shape
    // and the gate look shape-independent when it was not.
    ((*state >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let n_vis: usize = args.get(1).and_then(|v| v.parse().ok()).unwrap_or(1024);
    let nsplit: usize = args.get(2).and_then(|v| v.parse().ok()).unwrap_or(8);
    let chunk = n_vis.div_ceil(nsplit);
    println!("n_vis={n_vis} nsplit={nsplit} chunk={chunk} (split kernel scratch holds 256)");
    // The same contract `Inkling2DecodeRunner::attn_decode` enforces before it
    // takes the split path. Without this the harness dispatches a chunk the
    // kernel refuses, reads an untouched output buffer, and reports a relative
    // max of exactly 1.0 as if the merge were wrong - which is how S=1 and S=2
    // first appeared to fail. In the session those two fall back to
    // `attn_decode` and never reach here.
    if nsplit > 1 && chunk > 256 {
        println!("OUT-OF-CONTRACT: ceil(n_vis/nsplit)={chunk} > 256, the session falls back to attn_decode");
        return Ok(());
    }
    if nsplit == 1 {
        println!("OUT-OF-CONTRACT: nsplit=1 is the fallback arm, the session uses attn_decode");
        return Ok(());
    }

    let device = Device::system_default().ok_or_else(|| anyhow!("no Metal device"))?;
    let options = metal::CompileOptions::new();
    let lib = device
        .new_library_with_source(MATVEC_MSL, &options)
        .map_err(|e| anyhow!("MSL compile failed: {e}"))?;
    let pso = |name: &str| -> Result<metal::ComputePipelineState> {
        let f = lib.get_function(name, None).map_err(|e| anyhow!("{name} lookup: {e}"))?;
        device
            .new_compute_pipeline_state_with_function(&f)
            .map_err(|e| anyhow!("{name} pso: {e}"))
    };
    let p_attn = pso("attn_decode")?;
    let p_split = pso("attn_decode_split")?;
    let p_merge = pso("attn_decode_merge")?;
    let queue = device.new_command_queue();
    let shared = MTLResourceOptions::StorageModeShared;

    let mut st = 0x5eed_1234_u64;
    let dq = N_HEAD * HD;
    let dkv = N_KV * HD;
    let q: Vec<f32> = (0..dq).map(|_| lcg(&mut st)).collect();
    let rel: Vec<f32> = (0..N_HEAD * N_REL).map(|_| lcg(&mut st)).collect();
    let kc: Vec<f32> = (0..n_vis * dkv).map(|_| lcg(&mut st)).collect();
    let vc: Vec<f32> = (0..n_vis * dkv).map(|_| lcg(&mut st)).collect();
    let rel_bias: Vec<f32> = (0..EXTENT * N_REL).map(|_| lcg(&mut st)).collect();
    let sink: Vec<f32> = (0..N_HEAD).map(|_| lcg(&mut st)).collect();

    let buf = |v: &[f32]| device.new_buffer_with_data(v.as_ptr() as *const _, (v.len() * 4) as u64, shared);
    let (qb, rb, kb, vb, bb, sb) = (buf(&q), buf(&rel), buf(&kc), buf(&vc), buf(&rel_bias), buf(&sink));
    let out_a = device.new_buffer((dq * 4) as u64, shared);
    let out_b = device.new_buffer((dq * 4) as u64, shared);
    let slots = N_HEAD * nsplit;
    let pm = device.new_buffer((slots * 4) as u64, shared);
    let pl = device.new_buffer((slots * 4) as u64, shared);
    let pacc = device.new_buffer((slots * HD * 4) as u64, shared);

    let inv_sqrt_hd = 1.0f32 / (HD as f32).sqrt();
    let u = |x: usize| x as u32;

    // Reference: the single kernel, one threadgroup per head.
    {
        let cmd = queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&p_attn);
        for (i, b) in [&qb, &rb, &kb, &vb, &bb, &sb, &out_a].iter().enumerate() {
            enc.set_buffer(i as u64, Some(b), 0);
        }
        for (i, v) in [u(N_HEAD), u(N_KV), u(HD), u(N_REL), u(EXTENT), u(n_vis - 1), 0].iter().enumerate() {
            enc.set_bytes(7 + i as u64, 4, v as *const u32 as *const _);
        }
        enc.set_bytes(14, 4, &inv_sqrt_hd as *const f32 as *const _);
        enc.dispatch_thread_groups(MTLSize::new(N_HEAD as u64, 1, 1), MTLSize::new(HD as u64, 1, 1));
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();
    }

    // Under test: split + merge in ONE encoder with a resource barrier between
    // them, exactly as `run_chained` encodes it in the session. Two separate
    // encoders raced here and must not be used.
    {
        let cmd = queue.new_command_buffer();
        let e1 = cmd.new_compute_command_encoder();
        e1.set_compute_pipeline_state(&p_split);
        for (i, b) in [&qb, &rb, &kb, &vb, &bb, &pm, &pl, &pacc].iter().enumerate() {
            e1.set_buffer(i as u64, Some(b), 0);
        }
        for (i, v) in [u(N_HEAD), u(N_KV), u(HD), u(N_REL), u(EXTENT), u(n_vis - 1), 0].iter().enumerate() {
            e1.set_bytes(8 + i as u64, 4, v as *const u32 as *const _);
        }
        e1.set_bytes(15, 4, &inv_sqrt_hd as *const f32 as *const _);
        e1.set_bytes(16, 4, &u(nsplit) as *const u32 as *const _);
        e1.dispatch_thread_groups(MTLSize::new(slots as u64, 1, 1), MTLSize::new(HD as u64, 1, 1));
        e1.memory_barrier_with_resources(&[&pm, &pl, &pacc]);
        let e2 = &e1;
        e2.set_compute_pipeline_state(&p_merge);
        for (i, b) in [&pm, &pl, &pacc, &sb, &out_b].iter().enumerate() {
            e2.set_buffer(i as u64, Some(b), 0);
        }
        for (i, v) in [u(N_HEAD), u(HD), u(nsplit)].iter().enumerate() {
            e2.set_bytes(5 + i as u64, 4, v as *const u32 as *const _);
        }
        e2.dispatch_thread_groups(MTLSize::new(N_HEAD as u64, 1, 1), MTLSize::new(HD as u64, 1, 1));
        e1.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();
    }

    let a = unsafe { std::slice::from_raw_parts(out_a.contents() as *const f32, dq) };
    let b = unsafe { std::slice::from_raw_parts(out_b.contents() as *const f32, dq) };
    let csum: f64 = a.iter().map(|v| *v as f64).sum();
    println!("ref checksum={csum:.6} (must differ with n_vis, or the kernel is ignoring it)");
    let max_abs = a.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let max_diff = a.iter().zip(b).fold(0.0f32, |m, (x, y)| m.max((x - y).abs()));
    let dot: f64 = a.iter().zip(b).map(|(x, y)| *x as f64 * *y as f64).sum();
    let na: f64 = a.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
    let nb: f64 = b.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
    let cosine = dot / (na * nb);
    let rel_max = max_diff / max_abs.max(f32::MIN_POSITIVE);
    let finite = b.iter().all(|v| v.is_finite());
    println!("max|ref|={max_abs:.6e} max|diff|={max_diff:.6e} relative max={rel_max:.4e} cosine={cosine:.12} finite={finite}");
    // 5e-5 is the campaign's own probe gate; f32 reassociation over 1,024 rows
    // lands orders of magnitude inside it.
    let pass = finite && rel_max <= 5e-5 && cosine >= 0.999999;
    println!("{}", if pass { "PASS" } else { "FAIL" });
    if !pass {
        std::process::exit(3);
    }
    Ok(())
}
