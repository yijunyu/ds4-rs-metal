//! Round 45: measure the expert matvec off the model.
//!
//! Round 44's decode-scoped table puts 37.7-44.7% of the warm token in
//! `expert_encoder`: 0.60-0.82 s per token over 48 command buffers, 12.446 to
//! 17.167 ms each. From the kernels and the tensor shapes that is 76.31 MB per
//! layer-token (8 experts x 9.54 MB), so the engine sees 4.45-6.13 GB/s on a
//! host whose DRAM reaches about 800 GB/s - 0.6-0.8% of peak. Two rounds have
//! tried to move it (round 42: eight threads per row; round 43: no-copy
//! binding) and neither touched the warm step.
//!
//! This binary takes the kernel away from the engine: no model, no 88 GB
//! server, no 25-minute prefill. It runs the REAL kernels at the REAL shapes on
//! synthetic resident buffers, and sweeps the one thing round 42 and round 43
//! could not have reached - the address space of the dequantisation tables and
//! the activation vector, which both kernels index NON-UNIFORMLY out of
//! `constant`.
//!
//! `cargo run --release -p ds4_metal --bin expert_matvec_bench -- [reps]`
//!
//! Exit 0 on a clean sweep, 3 if any arm disagrees numerically with the
//! shipping kernel (that arm's timing is then void, not a result).

use anyhow::{anyhow, Result};
use ds4_metal::inkling2_msl::MATVEC_MSL;
use metal::{Buffer, Device, MTLResourceOptions, MTLSize};

mod bench_msl;
use bench_msl::BENCH_MSL;

/// Inkling-2-Small, read from the GGUF: embedding_length and
/// expert_feed_forward_length. The dispatch shapes below are the session's own
/// (`8 * 2 * dexp` for gate_up, `8 * d` for down).
const D: usize = 4608;
const DEXP: usize = 2304;
/// Experts selected per token-layer (`expert_used_count`), i.e. how many of
/// each kernel one `expert_encoder` command buffer carries.
const SEL: usize = 8;

/// A seeded LCG over [0, 256) bytes. The weight bytes decide the table indices,
/// so uniformly random bytes give a uniformly random index per lookup: maximal
/// divergence inside a simdgroup. Real IQ2_XXS indices are not uniform, so this
/// is the pessimistic end of the divergence the kernel meets - stated here
/// rather than discovered afterwards.
fn lcg_byte(state: &mut u64) -> u8 {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (*state >> 33) as u8
}

fn lcg_f32(state: &mut u64) -> f32 {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*state >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
}

struct Shape {
    name: &'static str,
    /// Output rows, and the `rows` argument.
    rows: usize,
    /// Elements per row, i.e. the length of `x`.
    cols: usize,
    /// Bytes per 256-element block: 66 for IQ2_XXS, 98 for IQ3_XXS.
    block_bytes: usize,
    /// (shipping kernel, threadgroup-tables, all-device, threadgroup+device x)
    arms: [(&'static str, &'static str); 4],
}

fn buf_from<T: Copy>(device: &Device, v: &[T]) -> Buffer {
    device.new_buffer_with_data(
        v.as_ptr() as *const _,
        std::mem::size_of_val(v) as u64,
        MTLResourceOptions::StorageModeShared,
    )
}

fn read_f32(b: &Buffer, n: usize) -> Vec<f32> {
    let p = b.contents() as *const f32;
    (0..n).map(|i| unsafe { *p.add(i) }).collect()
}

/// Relative max difference and cosine against a reference, over `n` rows.
fn compare(a: &[f32], b: &[f32]) -> (f32, f64, bool) {
    let mut amax = 0.0f32;
    for v in a {
        amax = amax.max(v.abs());
    }
    let scale = if amax > 0.0 { amax } else { 1.0 };
    let mut rel = 0.0f32;
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    let mut finite = true;
    for (x, y) in a.iter().zip(b.iter()) {
        if !y.is_finite() {
            finite = false;
        }
        rel = rel.max((x - y).abs() / scale);
        dot += (*x as f64) * (*y as f64);
        na += (*x as f64) * (*x as f64);
        nb += (*y as f64) * (*y as f64);
    }
    let cos = if na > 0.0 && nb > 0.0 { dot / (na.sqrt() * nb.sqrt()) } else { 0.0 };
    (rel, cos, finite)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let reps: usize = args.get(1).and_then(|v| v.parse().ok()).unwrap_or(5);

    let shapes = [
        Shape {
            name: "gate_up IQ2_XXS",
            rows: 2 * DEXP,
            cols: D,
            block_bytes: 66,
            arms: [
                ("A constant (shipping)", "expert_matvec_iq2xxs_s8"),
                ("B threadgroup tables", "bench_iq2xxs_tg"),
                ("C all device", "bench_iq2xxs_dev"),
                ("D tg tables, device x", "bench_iq2xxs_tgdev"),
            ],
        },
        Shape {
            name: "down IQ3_XXS",
            rows: D,
            cols: DEXP,
            block_bytes: 98,
            arms: [
                ("A constant (shipping)", "expert_matvec_iq3xxs_s8"),
                ("B threadgroup tables", "bench_iq3xxs_tg"),
                ("C all device", "bench_iq3xxs_dev"),
                ("D tg tables, device x", "bench_iq3xxs_tgdev"),
            ],
        },
    ];

    let device = Device::system_default().ok_or_else(|| anyhow!("no Metal device"))?;
    let options = metal::CompileOptions::new();
    let source = format!("{MATVEC_MSL}\n{BENCH_MSL}");
    let lib = device
        .new_library_with_source(&source, &options)
        .map_err(|e| anyhow!("MSL compile failed: {e}"))?;
    let queue = device.new_command_queue();
    let mut failures = 0usize;
    let mut per_layer_ms = 0.0f64;

    for sh in &shapes {
        let blocks_per_row = sh.cols / 256;
        let wbytes = sh.rows * blocks_per_row * sh.block_bytes;
        println!(
            "\n=== {} : {} rows x {} cols, {} blocks/row, {} B ({:.2} MB) per expert, {} experts per command buffer",
            sh.name,
            sh.rows,
            sh.cols,
            blocks_per_row,
            wbytes,
            wbytes as f64 / 1e6,
            SEL
        );

        let mut st = 0xC0FF_EE00_1234_5678u64;
        let mut w: Vec<u8> = (0..wbytes).map(|_| lcg_byte(&mut st)).collect();
        // Every block's first two bytes are an f16 scale. Uniformly random bits
        // land on exponent 0x1f once in 32, i.e. Inf or NaN, and with 9-18
        // blocks per row essentially every output row then came back NaN - the
        // first run of this bench reported `cos 0.000000000` on all four arms
        // for exactly that reason. Real GGUF scales are finite, so the scale is
        // forced into [0.5, 1.0) with a random sign and mantissa while every
        // other byte in the block stays uniformly random (the table indices,
        // which are what decides the divergence this round measures).
        for blk in w.chunks_mut(sh.block_bytes) {
            if blk.len() < 2 {
                continue;
            }
            let sign = (lcg_byte(&mut st) as u16 & 1) << 15;
            let mant = (lcg_byte(&mut st) as u16) | ((lcg_byte(&mut st) as u16 & 0x3) << 8);
            let bits = sign | (14u16 << 10) | mant;
            blk[0] = (bits & 0xff) as u8;
            blk[1] = (bits >> 8) as u8;
        }
        let x: Vec<f32> = (0..sh.cols).map(|_| lcg_f32(&mut st)).collect();
        // Tables: the real contents do not change the divergence (the indices
        // come from `w`), and every arm sees the same bytes, so the numeric
        // comparison is still exact-to-reassociation.
        let grid64: Vec<u64> = (0..256).map(|_| {
            let mut v = 0u64;
            for i in 0..8 {
                v |= (lcg_byte(&mut st) as u64) << (8 * i);
            }
            v
        }).collect();
        let grid32: Vec<u32> = grid64.iter().map(|v| *v as u32).collect();
        let ksigns: Vec<u8> = (0..128).map(|_| lcg_byte(&mut st)).collect();

        // SEL DISTINCT weight buffers, not one bound eight times. One buffer
        // reused is 5.47 MB read eight times, which lands in this host's system
        // level cache and reports a rate the engine can never see; the engine
        // draws eight different experts, 76.31 MB per layer-token. Measured
        // both ways: the shared-buffer form read 37.0 GB/s on gate_up.
        let wbs: Vec<Buffer> = (0..SEL)
            .map(|i| {
                let mut wi = w.clone();
                // Perturb each copy so no two are identical bytes, while the
                // f16 scales stay in the benign range the loop above set.
                for (j, b) in wi.iter_mut().enumerate() {
                    if j % sh.block_bytes >= 2 {
                        *b = b.wrapping_add((i as u8).wrapping_mul(37));
                    }
                }
                buf_from(&device, &wi)
            })
            .collect();
        let xb = buf_from(&device, &x);
        let gb = if sh.block_bytes == 66 { buf_from(&device, &grid64) } else { buf_from(&device, &grid32) };
        let sb = buf_from(&device, &ksigns);
        let ob = device.new_buffer(
            (SEL * sh.rows * 4) as u64,
            MTLResourceOptions::StorageModeShared,
        );

        let rows_u = sh.rows as u32;
        let bpr_u = blocks_per_row as u32;
        let threads = 8 * sh.rows;
        let tgs = threads.div_ceil(256);

        let mut reference: Option<Vec<f32>> = None;
        let mut best: Option<(f64, &str)> = None;

        for (label, fname) in &sh.arms {
            let f = match lib.get_function(fname, None) {
                Ok(f) => f,
                Err(e) => {
                    println!("  {label:24} MISSING: {fname} ({e})");
                    failures += 1;
                    continue;
                }
            };
            let pso = device
                .new_compute_pipeline_state_with_function(&f)
                .map_err(|e| anyhow!("{fname} pso: {e}"))?;

            // One command buffer carrying the layer's `SEL` dispatches of this
            // kernel: the engine's own shape, where the eight experts are
            // encoded back to back onto one serial encoder and waited once.
            let run = |n: usize| -> f64 {
                let cmd = queue.new_command_buffer();
                let enc = cmd.new_compute_command_encoder();
                for i in 0..n {
                    enc.set_compute_pipeline_state(&pso);
                    enc.set_buffer(0, Some(&wbs[i % wbs.len()]), 0);
                    enc.set_buffer(1, Some(&xb), 0);
                    enc.set_buffer(2, Some(&gb), 0);
                    enc.set_buffer(3, Some(&sb), 0);
                    enc.set_buffer(4, Some(&ob), (i * sh.rows * 4) as u64);
                    enc.set_bytes(5, 4, &rows_u as *const u32 as *const _);
                    enc.set_bytes(6, 4, &bpr_u as *const u32 as *const _);
                    enc.dispatch_thread_groups(
                        MTLSize::new(tgs as u64, 1, 1),
                        MTLSize::new(256, 1, 1),
                    );
                }
                enc.end_encoding();
                let t = std::time::Instant::now();
                cmd.commit();
                cmd.wait_until_completed();
                t.elapsed().as_secs_f64()
            };

            // Warm the pipeline and the pages before the clock starts.
            for _ in 0..2 {
                run(SEL);
            }
            let mut times: Vec<f64> = (0..reps).map(|_| run(SEL)).collect();
            times.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let med = times[times.len() / 2];
            let out = read_f32(&ob, SEL * sh.rows);

            // Self-consistency across repetitions: a missing barrier shows up
            // as a run that disagrees with its own siblings, not as a run that
            // disagrees with the reference (round 35 measured 4 of 20).
            let mut self_stable = true;
            for _ in 0..4 {
                run(SEL);
                let again = read_f32(&ob, SEL * sh.rows);
                let (rel, _, fin) = compare(&out, &again);
                if !fin || rel > 1e-6 {
                    self_stable = false;
                }
            }

            let per_disp_ms = med * 1e3 / SEL as f64;
            let gbs = (wbytes as f64 * SEL as f64) / med / 1e9;
            let note = match &reference {
                None => {
                    reference = Some(out.clone());
                    "reference".to_string()
                }
                Some(r) => {
                    let (rel, cos, fin) = compare(r, &out);
                    let ok = fin && rel <= 1e-6 && cos >= 0.999999;
                    if !ok {
                        failures += 1;
                    }
                    format!(
                        "{} rel {rel:.3e} cos {cos:.9}",
                        if ok { "agrees" } else { "DISAGREES" }
                    )
                }
            };
            if !self_stable {
                failures += 1;
            }
            println!(
                "  {label:24} {:8.3} ms / {SEL} dispatches, {per_disp_ms:7.3} ms each, {gbs:7.2} GB/s  [{note}{}]",
                med * 1e3,
                if self_stable { "" } else { ", SELF-UNSTABLE" }
            );
            if best.map_or(true, |(b, _)| med < b) {
                best = Some((med, label));
            }
            if *label == "A constant (shipping)" {
                per_layer_ms += med * 1e3;
            }
        }
        if let Some((b, label)) = best {
            println!("  fastest: {label} at {:.3} ms", b * 1e3);
        }
    }

    println!(
        "\nshipping arms summed: {per_layer_ms:.3} ms per layer-token against round 44's measured 12.446-17.167 ms per expert_encoder command buffer"
    );
    println!("(the engine's buffer also carries {SEL} situ_pair dispatches, which this bench does not time)");

    if failures > 0 {
        eprintln!("FAIL: {failures} arm(s) disagreed, were unstable, or were missing");
        std::process::exit(3);
    }
    println!("all arms agree with the shipping kernel");
    Ok(())
}

