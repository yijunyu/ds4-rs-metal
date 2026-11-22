//! What does the Q5_K matvec stream at, on synthetic weights of the model's own
//! type and shape? A price before a rewrite, and the test that keeps the price
//! honest.
//!
//! The decode census prices the attention-output stage at 24.0 ms GPU for
//! `attn_output_a` Q5_K `[4096, 8192]` plus `attn_output_b` Q5_K `[8192, 5120]`
//! over 40 layers -- about 2.07 GB a token, ~86 GB/s. Either the kernel is an
//! order of magnitude off the device's streaming rate or the site's time is
//! page faults, and the two call for opposite next moves. Running the same
//! kernel on buffers that cannot fault settles it: this test measured
//! **62-102 GB/s**, so the site is the kernel.
//!
//! The shape here is the shape a stage that commits and waits per dispatch
//! pays. The difference between that and a throughput shape is the price of a
//! wait, not of a kernel, which is why the census's drain column matters as
//! much as its GPU column.
#![cfg(target_os = "macos")]

use ds4_metal::v41_bridge::{PlainWeight, V41Bridge};
use metal::{MTLResourceOptions, MTLSize};
use std::time::Instant;

const Q5K_BLOCK_BYTES: u64 = 176;
const QK_K: u64 = 256;
const NSG: u64 = 2;
const NR0: u64 = 2; // rows per simdgroup, from ds4_laguna_q5_K_matvec_f32

fn row_bytes(in_dim: u64) -> u64 {
    (in_dim / QK_K) * Q5K_BLOCK_BYTES
}

struct Shape {
    kernel: &'static str,
    in_dim: u64,
    out_dim: u64,
}

/// `n` dispatches, each in its own command buffer, committed and waited.
fn price(bridge: &V41Bridge, sh: &Shape, n: usize) -> (f64, u64) {
    let pso = bridge.ours_pipeline(sh.kernel).expect("q5_K matvec");
    let dev = bridge.device();
    let queue = dev.new_command_queue();
    let rb = row_bytes(sh.in_dim);
    let w = dev.new_buffer(sh.out_dim * rb, MTLResourceOptions::StorageModeShared);
    let y = dev.new_buffer(sh.in_dim * 4, MTLResourceOptions::StorageModeShared);
    let o = dev.new_buffer(sh.out_dim * 4, MTLResourceOptions::StorageModeShared);
    let grid = MTLSize::new(sh.out_dim / (NSG * NR0), 1, 1);
    let tg = MTLSize::new(NSG * 32, 1, 1);
    let t0 = Instant::now();
    for _ in 0..n {
        let cb = queue.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&pso);
        enc.set_buffer(0, Some(&w), 0);
        enc.set_buffer(1, Some(&y), 0);
        enc.set_buffer(2, Some(&o), 0);
        enc.set_bytes(3, 4, &(sh.in_dim as u32) as *const u32 as *const _);
        enc.set_bytes(4, 4, &(sh.out_dim as u32) as *const u32 as *const _);
        enc.set_bytes(5, 4, &1u32 as *const u32 as *const _);
        enc.set_bytes(6, 8, &rb as *const u64 as *const _);
        enc.dispatch_thread_groups(grid, tg);
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();
    }
    (t0.elapsed().as_secs_f64(), sh.out_dim * rb)
}

#[test]
fn the_q5_k_matvec_streams_at_the_production_geometry() {
    let bridge = match V41Bridge::open() {
        Ok(b) => b,
        Err(e) => {
            eprintln!("no Metal bridge here: {e}");
            return;
        }
    };
    let cases = [
        // Production issues one of these per group, eight a layer.
        (Shape { kernel: "laguna_q5_K_matvec_f32", in_dim: 4096, out_dim: 1024 }, 320usize),
        // One dispatch for all eight groups would cut seven dispatches a layer.
        (Shape { kernel: "laguna_q5_K_matvec_f32", in_dim: 4096, out_dim: 8192 }, 40),
        (Shape { kernel: "laguna_q5_K_matvec_f32", in_dim: 8192, out_dim: 5120 }, 40),
    ];
    for (sh, n) in cases {
        let (s, bytes) = price(&bridge, &sh, n);
        eprintln!(
            "{:<6}x{:<6} x{:<4} {:.1} GB/s  ({:.2} ms/dispatch, per_cb)",
            sh.in_dim,
            sh.out_dim,
            n,
            bytes as f64 * n as f64 / s / 1e9,
            s * 1e3 / n as f64,
        );
    }
}

/// Eight grouped dispatches (production) against one grouped-layout dispatch,
/// on the same weights and the same input: bit-identical rows and the rate of
/// each shape.
#[test]
fn the_grouped_q5_k_matvec_matches_the_eight_dispatches() {
    let bridge = match V41Bridge::open() {
        Ok(b) => b,
        Err(e) => {
            eprintln!("no Metal bridge here: {e}");
            return;
        }
    };
    let dev = bridge.device();
    let queue = dev.new_command_queue();
    let (in_dim, rank, groups) = (4096u64, 1024u64, 8u64);
    let out_dim = rank * groups;
    let rb = row_bytes(in_dim);

    let w = dev.new_buffer(out_dim * rb, MTLResourceOptions::StorageModeShared);
    let y = dev.new_buffer(groups * in_dim * 4, MTLResourceOptions::StorageModeShared);
    let a = dev.new_buffer(out_dim * 4, MTLResourceOptions::StorageModeShared);
    let b = dev.new_buffer(out_dim * 4, MTLResourceOptions::StorageModeShared);
    // Non-zero, non-uniform bytes: a zeros-only fixture cannot distinguish a
    // real dequant from one that silently reads nothing.
    unsafe {
        let p = w.contents() as *mut u8;
        for i in 0..(out_dim * rb) as usize {
            p.add(i).write(((i * 37 + 11) & 0xff) as u8);
        }
        let q = y.contents() as *mut f32;
        for i in 0..(groups * in_dim) as usize {
            q.add(i).write(((i % 97) as f32 - 48.0) / 48.0);
        }
    }

    let legacy = bridge.ours_pipeline("laguna_q5_K_matvec_f32").expect("q5_K");
    let grouped = bridge
        .ours_pipeline("laguna_q5_K_matvec_grouped_f32")
        .expect("grouped q5_K");
    let t0 = Instant::now();
    for _ in 0..40 {
        let cb = queue.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&legacy);
        enc.set_buffer(0, Some(&w), 0);
        for g in 0..groups {
            enc.set_buffer(1, Some(&y), g * in_dim * 4);
            enc.set_buffer(2, Some(&a), g * rank * 4);
            enc.set_bytes(3, 4, &(in_dim as u32) as *const u32 as *const _);
            enc.set_bytes(4, 4, &(rank as u32) as *const u32 as *const _);
            enc.set_bytes(5, 4, &1u32 as *const u32 as *const _);
            enc.set_bytes(6, 8, &rb as *const u64 as *const _);
            enc.dispatch_thread_groups(
                MTLSize::new(rank / (NSG * NR0), 1, 1),
                MTLSize::new(NSG * 32, 1, 1),
            );
        }
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();
    }
    let legacy_s = t0.elapsed().as_secs_f64();

    let t0 = Instant::now();
    for _ in 0..40 {
        let cb = queue.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&grouped);
        enc.set_buffer(0, Some(&w), 0);
        enc.set_buffer(1, Some(&y), 0);
        enc.set_buffer(2, Some(&b), 0);
        enc.set_bytes(3, 4, &(in_dim as u32) as *const u32 as *const _);
        enc.set_bytes(4, 4, &(out_dim as u32) as *const u32 as *const _);
        enc.set_bytes(5, 4, &1u32 as *const u32 as *const _);
        enc.set_bytes(6, 8, &rb as *const u64 as *const _);
        enc.set_bytes(7, 4, &(rank as u32) as *const u32 as *const _);
        enc.dispatch_thread_groups(
            MTLSize::new(out_dim / (NSG * NR0), 1, 1),
            MTLSize::new(NSG * 32, 1, 1),
        );
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();
    }
    let grouped_s = t0.elapsed().as_secs_f64();

    let bytes = (out_dim * rb) as f64;
    let (pa, pb) = unsafe {
        (
            std::slice::from_raw_parts(a.contents() as *const f32, out_dim as usize),
            std::slice::from_raw_parts(b.contents() as *const f32, out_dim as usize),
        )
    };
    let mismatched = pa.iter().zip(pb).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
    eprintln!(
        "grouped: 8 dispatches {:.1} GB/s ({:.2} ms) vs 1 dispatch {:.1} GB/s ({:.2} ms); \
         {mismatched} of {out_dim} rows differ",
        bytes * 40.0 / legacy_s / 1e9,
        legacy_s * 1e3 / 40.0,
        bytes * 40.0 / grouped_s / 1e9,
        grouped_s * 1e3 / 40.0,
    );
    assert_eq!(mismatched, 0, "the grouped kernel changed a row");
}

/// Is the kernel limited by its dequant arithmetic or by the loads? The
/// load-only variant reads the same bytes and does almost no math; a large gap
/// means the next move is a cheaper dot (quantised activations), not a load
/// rewrite.
/// THE HARNESS'S OWN WAIT, priced against the kernel it is measuring.
///
/// `price()` opens a command buffer per dispatch, commits it, and BLOCKS. Every
/// GB/s figure this file prints is therefore routed through a per-dispatch
/// submit-and-wait that production does not pay: production batches dispatches
/// into one buffer. The diagnosis round priced an EMPTY command buffer's
/// commit+wait at 0.024 ms, which over 40 dispatches is ~1 ms of a ~20 ms shape.
///
/// This times the same work with the wait HOISTED -- commit every dispatch,
/// wait once at the end -- so the difference is the harness, not the kernel.
#[test]
fn the_microbench_wait_is_priced_against_the_kernel() {
    let bridge = match V41Bridge::open() {
        Ok(b) => b,
        Err(e) => {
            eprintln!("no Metal bridge here: {e}");
            return;
        }
    };
    let (in_dim, out_dim, n) = (4096u64, 8192u64, 40usize);
    let rb = row_bytes(in_dim);
    let dev = bridge.device();
    let w = dev.new_buffer(out_dim * rb, MTLResourceOptions::StorageModeShared);
    let y = dev.new_buffer(in_dim * 4, MTLResourceOptions::StorageModeShared);
    let o = dev.new_buffer(out_dim * 4, MTLResourceOptions::StorageModeShared);
    let bytes = out_dim * rb;

    let run = |hoist: bool| -> f64 {
        // Warm once, then time.
        for _ in 0..2 {
            let pso = bridge.ours_pipeline("laguna_q5_K_matvec_f32").expect("pso");
            let queue = dev.new_command_queue();
            let grid = MTLSize::new(out_dim / (NSG * NR0), 1, 1);
            let tg = MTLSize::new(NSG * 32, 1, 1);
            let mut cbs = Vec::new();
            for _ in 0..n {
                let cb = queue.new_command_buffer();
                {
                    let enc = cb.new_compute_command_encoder();
                    enc.set_compute_pipeline_state(&pso);
                    enc.set_buffer(0, Some(&w), 0);
                    enc.set_buffer(1, Some(&y), 0);
                    enc.set_buffer(2, Some(&o), 0);
                    enc.set_bytes(3, 4, &(in_dim as u32) as *const u32 as *const _);
                    enc.set_bytes(4, 4, &(out_dim as u32) as *const u32 as *const _);
                    enc.set_bytes(5, 4, &1u32 as *const u32 as *const _);
                    enc.set_bytes(6, 8, &rb as *const u64 as *const _);
                    enc.dispatch_thread_groups(grid, tg);
                    enc.end_encoding();
                }
                cb.commit();
                if hoist {
                    cbs.push(cb);
                } else {
                    cb.wait_until_completed();
                }
            }
            for cb in &cbs {
                cb.wait_until_completed();
            }
        }
        let pso = bridge.ours_pipeline("laguna_q5_K_matvec_f32").expect("pso");
        let queue = dev.new_command_queue();
        let grid = MTLSize::new(out_dim / (NSG * NR0), 1, 1);
        let tg = MTLSize::new(NSG * 32, 1, 1);
        let t0 = Instant::now();
        let mut cbs = Vec::new();
        for _ in 0..n {
            let cb = queue.new_command_buffer();
            {
                let enc = cb.new_compute_command_encoder();
                enc.set_compute_pipeline_state(&pso);
                enc.set_buffer(0, Some(&w), 0);
                enc.set_buffer(1, Some(&y), 0);
                enc.set_buffer(2, Some(&o), 0);
                enc.set_bytes(3, 4, &(in_dim as u32) as *const u32 as *const _);
                enc.set_bytes(4, 4, &(out_dim as u32) as *const u32 as *const _);
                enc.set_bytes(5, 4, &1u32 as *const u32 as *const _);
                enc.set_bytes(6, 8, &rb as *const u64 as *const _);
                enc.dispatch_thread_groups(grid, tg);
                enc.end_encoding();
            }
            cb.commit();
            if hoist {
                cbs.push(cb);
            } else {
                cb.wait_until_completed();
            }
        }
        for cb in &cbs {
            cb.wait_until_completed();
        }
        t0.elapsed().as_secs_f64()
    };

    let mut per = Vec::new();
    let mut hoisted = Vec::new();
    for k in 0..4 {
        if k % 2 == 0 {
            per.push(run(false));
            hoisted.push(run(true));
        } else {
            hoisted.push(run(true));
            per.push(run(false));
        }
    }
    let med = |v: &mut Vec<f64>| {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 2]
    };
    let (p, h) = (med(&mut per), med(&mut hoisted));
    eprintln!(
        "4096x8192 n={n}: wait-per-dispatch {:.1} GB/s ({:.4} ms/dispatch) | hoisted {:.1} GB/s ({:.4} ms/dispatch) | harness share {:.1}%",
        bytes as f64 * n as f64 / p / 1e9,
        p * 1e3 / n as f64,
        bytes as f64 * n as f64 / h / 1e9,
        h * 1e3 / n as f64,
        100.0 * (p - h) / p
    );
    // MEASURED 2026-11-22: hoisting the wait nearly DOUBLES the rate (48 -> 90 GB/s,
    // harness share 46-52% over three runs). So this file's GB/s figures are
    // LATENCY per dispatch, not throughput, and every top-site number quoted from
    // it is a serialized figure. The served path batches, so throughput is the
    // relevant one there. This asserts the measured state so a future edit that
    // silently re-serializes the harness is visible.
    assert!(
        (p - h) / p > 0.20,
        "the per-dispatch wait no longer dominates ({:.1}%): either the harness changed or the \
         machine did, and the GB/s figures in this file mean something different than they did",
        100.0 * (p - h) / p
    );
}

/// Is the hoisted q5_K rate a CACHE figure or a streaming one?
///
/// Round 9 removed the harness's per-dispatch wait and the top-site matvec
/// reached ~90 GB/s against the dense sites' ~297. Round 8 showed the gap is not
/// arithmetic (24%). The remaining question this can answer without touching the
/// kernel: the microbench re-reads the SAME 8192 rows (58 MB) for all 40
/// dispatches, so after the first the weights may be resident. Here each
/// dispatch reads a DIFFERENT slice from a buffer 8x larger, same bytes a
/// dispatch, same dispatch count.
#[test]
fn the_hoisted_rate_is_priced_cold_and_hot() {
    let bridge = match V41Bridge::open() {
        Ok(b) => b,
        Err(e) => {
            eprintln!("no Metal bridge here: {e}");
            return;
        }
    };
    let (in_dim, out_dim, n) = (4096u64, 8192u64, 40usize);
    let rb = row_bytes(in_dim);
    let dev = bridge.device();
    let slice = out_dim * rb;
    let slots = 8u64;
    // One buffer holding `slots` DIFFERENT weight sets, so a cold arm can read a
    // different 1.4 MB every dispatch while the hot arm re-reads the first.
    let w = dev.new_buffer(slice * slots, MTLResourceOptions::StorageModeShared);
    let y = dev.new_buffer(in_dim * 4, MTLResourceOptions::StorageModeShared);
    let o = dev.new_buffer(out_dim * 4, MTLResourceOptions::StorageModeShared);
    unsafe {
        let p = w.contents() as *mut u8;
        for i in 0..(slice * slots) as usize {
            p.add(i).write(((i * 37 + 11) & 0xff) as u8);
        }
    }
    let run = |cold: bool| -> f64 {
        let pso = bridge.ours_pipeline("laguna_q5_K_matvec_f32").expect("pso");
        let queue = dev.new_command_queue();
        let grid = MTLSize::new(out_dim / (NSG * NR0), 1, 1);
        let tg = MTLSize::new(NSG * 32, 1, 1);
        for _ in 0..2 {
            let cb = queue.new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&pso);
            enc.set_buffer(0, Some(&w), 0);
            enc.set_buffer(1, Some(&y), 0);
            enc.set_buffer(2, Some(&o), 0);
            enc.set_bytes(3, 4, &(in_dim as u32) as *const u32 as *const _);
            enc.set_bytes(4, 4, &(out_dim as u32) as *const u32 as *const _);
            enc.set_bytes(5, 4, &1u32 as *const u32 as *const _);
            enc.set_bytes(6, 8, &rb as *const u64 as *const _);
            enc.dispatch_thread_groups(grid, tg);
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
        }
        let t0 = Instant::now();
        let mut cbs = Vec::new();
        for i in 0..n {
            let cb = queue.new_command_buffer();
            {
                let enc = cb.new_compute_command_encoder();
                enc.set_compute_pipeline_state(&pso);
                let off = if cold { (i as u64 % slots) * slice } else { 0 };
                enc.set_buffer(0, Some(&w), off);
                enc.set_buffer(1, Some(&y), 0);
                enc.set_buffer(2, Some(&o), 0);
                enc.set_bytes(3, 4, &(in_dim as u32) as *const u32 as *const _);
                enc.set_bytes(4, 4, &(out_dim as u32) as *const u32 as *const _);
                enc.set_bytes(5, 4, &1u32 as *const u32 as *const _);
                enc.set_bytes(6, 8, &rb as *const u64 as *const _);
                enc.dispatch_thread_groups(grid, tg);
                enc.end_encoding();
            }
            cb.commit();
            cbs.push(cb);
        }
        for cb in &cbs {
            cb.wait_until_completed();
        }
        t0.elapsed().as_secs_f64()
    };
    let med = |v: &mut Vec<f64>| {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 2]
    };
    let (mut hot, mut cold) = (Vec::new(), Vec::new());
    for k in 0..4 {
        if k % 2 == 0 {
            hot.push(run(false));
            cold.push(run(true));
        } else {
            cold.push(run(true));
            hot.push(run(false));
        }
    }
    let (h, c) = (med(&mut hot), med(&mut cold));
    let bytes = slice;
    eprintln!(
        "4096x8192 n={n} hoisted: hot {:.1} GB/s ({:.4} ms/dispatch) | cold {:.1} GB/s ({:.4} ms/dispatch) | cold/hot {:.3}",
        bytes as f64 * n as f64 / h / 1e9,
        h * 1e3 / n as f64,
        bytes as f64 * n as f64 / c / 1e9,
        c * 1e3 / n as f64,
        c / h
    );
    assert!(
        c / h > 0.40,
        "the cold rate is {:.0}% of the hot one: the hoisted 90 GB/s is largely a CACHE figure, \
         so the served path, which streams fresh experts each token, is closer to the cold one",
        100.0 * c / h
    );
}

// CRSI round 11 tried to separate "bytes used per 176-byte block" from "blocks
// a row" by holding out_dim fixed across in_dim = 2048/4096/8192. It produced
// 16.5, 2.7 and 46.5 GB/s for 8, 16 and 32 blocks -- a 17x spread with the
// MIDDLE shape slowest, which no monotone mechanism explains -- because `price()`
// still waits per dispatch (row 173) and the serialized figure then moves with
// dispatch count rather than with the variable under test. The variant was
// REMOVED rather than left in the suite: an instrument that cannot answer its
// question should not print a number that looks like one. Re-testing the block
// count needs the hoisted submission from
// `the_microbench_wait_is_priced_against_the_kernel` as the harness.

/// Is the deficit the USE of each block, or the NUMBER of blocks a row?
///
/// Round 11 asked this and failed on its own instrument: `price()` blocks per
/// dispatch, so a serialized figure moved with dispatch count rather than with
/// the variable under test, and three shapes read 16.5 / 2.7 / 46.5 GB/s with
/// the middle one slowest. Round 173 priced that wait at 46-52% and left the
/// hoisted harness above. This is the same question on that harness.
///
/// `out_dim` is held at 8192 so the GRID WIDTH is constant; `in_dim` varies
/// 2048 / 4096 / 8192 = 8 / 16 / 32 blocks a row, and bytes a dispatch scale
/// with it. The test is whether ms/dispatch tracks bytes linearly.
#[test]
fn the_q5k_block_count_is_priced_on_the_hoisted_path() {
    let bridge = match V41Bridge::open() {
        Ok(b) => b,
        Err(e) => {
            eprintln!("no Metal bridge here: {e}");
            return;
        }
    };
    let out_dim = 8192u64;
    let n = 20usize;
    let med = |v: &mut Vec<f64>| {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 2]
    };
    let mut measured: Vec<(u64, f64, f64)> = Vec::new();
    for in_dim in [2048u64, 4096, 8192] {
        let rb = row_bytes(in_dim);
        let slice = out_dim * rb;
        let dev = bridge.device();
        let w = dev.new_buffer(slice, MTLResourceOptions::StorageModeShared);
        let y = dev.new_buffer(in_dim * 4, MTLResourceOptions::StorageModeShared);
        let o = dev.new_buffer(out_dim * 4, MTLResourceOptions::StorageModeShared);
        unsafe {
            let p = w.contents() as *mut u8;
            for i in 0..slice as usize {
                p.add(i).write(((i * 37 + 11) & 0xff) as u8);
            }
        }
        let pso = bridge.ours_pipeline("laguna_q5_K_matvec_f32").expect("pso");
        let queue = dev.new_command_queue();
        let grid = MTLSize::new(out_dim / (NSG * NR0), 1, 1);
        let tg = MTLSize::new(NSG * 32, 1, 1);
        let mut run = || -> f64 {
            // Hoisted: commit every dispatch, wait once.
            let t0 = Instant::now();
            let mut cbs = Vec::new();
            for _ in 0..n {
                let cb = queue.new_command_buffer();
                {
                    let enc = cb.new_compute_command_encoder();
                    enc.set_compute_pipeline_state(&pso);
                    enc.set_buffer(0, Some(&w), 0);
                    enc.set_buffer(1, Some(&y), 0);
                    enc.set_buffer(2, Some(&o), 0);
                    enc.set_bytes(3, 4, &(in_dim as u32) as *const u32 as *const _);
                    enc.set_bytes(4, 4, &(out_dim as u32) as *const u32 as *const _);
                    enc.set_bytes(5, 4, &1u32 as *const u32 as *const _);
                    enc.set_bytes(6, 8, &rb as *const u64 as *const _);
                    enc.dispatch_thread_groups(grid, tg);
                    enc.end_encoding();
                }
                cb.commit();
                cbs.push(cb);
            }
            for cb in &cbs {
                cb.wait_until_completed();
            }
            t0.elapsed().as_secs_f64()
        };
        for _ in 0..2 {
            let _ = run();
        }
        let mut v = Vec::new();
        for _ in 0..4 {
            v.push(run());
        }
        let s = med(&mut v);
        let bytes = slice as f64;
        measured.push((in_dim, s * 1e3 / n as f64, bytes * n as f64 / s / 1e9));
    }
    for (in_dim, ms, gbs) in &measured {
        eprintln!(
            "in_dim {in_dim:>5} ({} blocks/row): {ms:.4} ms/dispatch, {gbs:.1} GB/s",
            in_dim / 256
        );
    }
    // MEASURED 2026-11-22, and the rounding went the OPPOSITE way to the
    // prediction: ms/dispatch is SUB-linear in in_dim, so the rate RISES with
    // the work a dispatch carries (79.8 -> 114.8 -> 159.5 GB/s). A fixed cost per
    // dispatch is amortising, which is not "the block count carries a cost" --
    // it is the per-dispatch overhead rows 141-159 spent their time on. So the
    // block count is NOT a tiling lever, and the correct assertion is that the
    // rate improves with work rather than staying flat.
    let mut worst_sub = 0.0f64;
    for w in measured.windows(2) {
        let (i0, ms0, g0) = w[0];
        let (i1, ms1, g1) = w[1];
        let linear_ms = ms0 * (i1 as f64 / i0 as f64);
        let dev = (linear_ms - ms1) / linear_ms;
        worst_sub = worst_sub.max(dev);
        eprintln!(
            "  in_dim {i0}->{i1}: {ms0:.4}->{ms1:.4} ms ({:.2}x for {:.0}x bytes), {g0:.1}->{g1:.1} GB/s",
            ms1 / ms0,
            i1 as f64 / i0 as f64
        );
    }
    eprintln!(
        "worst shortfall from linear: {:.1}% -- the rate RISES with work per dispatch, so the \
         cost is per-dispatch overhead, not per block",
        worst_sub * 100.0
    );
    assert!(
        measured[2].2 > measured[0].2 * 1.5,
        "the rate no longer rises with work per dispatch: {:.1} vs {:.1} GB/s. That would mean \
         the per-dispatch overhead this measured has gone, and the block-count question is open again",
        measured[2].2,
        measured[0].2
    );
}

// CRSI round 14 tried to price the q5_K access PATTERN against a contiguous
// reader at matched bytes, using the two existing kernels through
// `matmul_plain`. It could not answer the question: `matmul_plain` allocates,
// waits and reads the result back on every call, so BOTH arms came out at about
// 30 GB/s (q5_K 28.9, f32 30.4) and their ratio, 0.951, is a comparison of two
// readbacks rather than of two load patterns. The variant was REMOVED rather
// than left in the suite printing a ratio nobody can interpret. Answering it
// needs the hoisted submission plus an encoder-level call for each kernel, which
// `encode_matvec_args_n` already exposes privately; that is the next arm.

/// Round 14's diagnosis, checked: does the READBACK alone explain 30 GB/s?
///
/// Round 14 compared q5_K against f32 through `matmul_plain` and got 28.9 and
/// 30.4 GB/s -- both arms pinned near 30, which it read as two readbacks rather
/// than two load patterns. This prices the f32 arm alone twice: through
/// `matmul_plain` (allocate + commit + WAIT + copy per call) and through the
/// encoder seam with the wait hoisted. If the diagnosis is right the second arm
/// is several times faster on the same bytes.
#[test]
fn the_readback_explains_the_30_gbs_ceiling() {
    let bridge = match V41Bridge::open() {
        Ok(b) => b,
        Err(e) => {
            eprintln!("no Metal bridge here: {e}");
            return;
        }
    };
    let (in_dim, out_dim, n) = (1408u32, 8192u64, 8usize);
    let bytes = in_dim as u64 * 4 * out_dim;
    let w = vec![0x2bu8; bytes as usize];
    let x = vec![0.01f32; in_dim as usize];
    let dev = bridge.device();
    let xbuf = dev.new_buffer_with_data(
        x.as_ptr() as *const _, (x.len() * 4) as u64, MTLResourceOptions::StorageModeShared,
    );
    let obuf = dev.new_buffer(out_dim * 4, MTLResourceOptions::StorageModeShared);
    // The weight goes into ONE device buffer up front. Without this the hoisted
    // arm pays `weight_buffer`'s per-call host COPY for an unregistered slice --
    // 46 MB a call -- and measures 8x slower than the arm it is meant to expose.
    let wbuf = dev.new_buffer_with_data(
        w.as_ptr() as *const _, w.len() as u64, MTLResourceOptions::StorageModeShared,
    );
    let queue = dev.new_command_queue();

    // Arm A: the public entry point, which waits and copies back per call.
    for _ in 0..2 { let _ = bridge.matmul_plain(&w, PlainWeight::F32, in_dim, out_dim as u32, &x); }
    let t0 = Instant::now();
    for _ in 0..n {
        let r = bridge.matmul_plain(&w, PlainWeight::F32, in_dim, out_dim as u32, &x).expect("plain");
        std::hint::black_box(&r);
    }
    let a = t0.elapsed().as_secs_f64();

    // Arm B: the same dispatch with the wait hoisted.
    let run_hoisted = || -> f64 {
        let t0 = Instant::now();
        let mut cbs = Vec::new();
        for _ in 0..n {
            let cb = queue.new_command_buffer();
            bridge
                .encode_plain_matvec_for_test(
                    &cb, &w, PlainWeight::F32, in_dim, out_dim as u32, &xbuf, &obuf,
                    Some((&wbuf, 0)),
                )
                .expect("encode");
            cb.commit();
            cbs.push(cb);
        }
        for cb in &cbs { cb.wait_until_completed(); }
        t0.elapsed().as_secs_f64()
    };
    let _ = run_hoisted();
    let b = run_hoisted();

    let ga = bytes as f64 * n as f64 / a / 1e9;
    let gb = bytes as f64 * n as f64 / b / 1e9;
    eprintln!("f32 {} B/dispatch: matmul_plain {ga:.1} GB/s, hoisted {gb:.1} GB/s, {:.2}x", bytes, gb / ga);
    assert!(
        gb > ga * 2.0,
        "the hoisted arm reached only {gb:.1} GB/s against {ga:.1}: the readback does NOT explain the \
         30 GB/s ceiling, so round 14's diagnosis is wrong and something else pins both arms"
    );
}

/// Round 14's actual question, on the harness round 15 fixed: does the q5_K
/// access PATTERN cost anything against a contiguous reader of the same bytes?
///
/// Both arms now run hoisted with a prebuilt weight buffer, which is what made
/// 279.8 GB/s reachable for f32. Matched bytes: a q5_K row is (in/256)*176 B; an
/// f32 row is in*4 B, so in_f32 = in_q5K * 176 / 1024.
#[test]
fn the_q5k_pattern_is_priced_on_the_hoisted_path() {
    let bridge = match V41Bridge::open() {
        Ok(b) => b,
        Err(e) => {
            eprintln!("no Metal bridge here: {e}");
            return;
        }
    };
    let out_dim = 8192u64;
    let n = 8usize;
    let med = |v: &mut Vec<f64>| {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 2]
    };
    let dev = bridge.device();
    let queue = dev.new_command_queue();
    let mut rates: Vec<(&str, f64)> = Vec::new();
    for (name, in_dim, kind) in [
        ("q5_K", 8192u32, PlainWeight::Q5_K),
        ("f32 ", 1408u32, PlainWeight::F32),
    ] {
        let bytes: u64 = match kind {
            PlainWeight::F32 => in_dim as u64 * 4 * out_dim,
            _ => (in_dim as u64 / 256) * 176 * out_dim,
        };
        let w = vec![0x2bu8; bytes as usize];
        let x = vec![0.01f32; in_dim as usize];
        let wbuf = dev.new_buffer_with_data(
            w.as_ptr() as *const _, w.len() as u64, MTLResourceOptions::StorageModeShared,
        );
        let xbuf = dev.new_buffer_with_data(
            x.as_ptr() as *const _, (x.len() * 4) as u64, MTLResourceOptions::StorageModeShared,
        );
        let obuf = dev.new_buffer(out_dim * 4, MTLResourceOptions::StorageModeShared);
        let run = || -> f64 {
            let t0 = Instant::now();
            let mut cbs = Vec::new();
            for _ in 0..n {
                let cb = queue.new_command_buffer();
                bridge
                    .encode_plain_matvec_for_test(
                        &cb, &w, kind, in_dim, out_dim as u32, &xbuf, &obuf, Some((&wbuf, 0)),
                    )
                    .expect("encode");
                cb.commit();
                cbs.push(cb);
            }
            for cb in &cbs {
                cb.wait_until_completed();
            }
            t0.elapsed().as_secs_f64()
        };
        let _ = run();
        let mut v = Vec::new();
        for _ in 0..4 {
            v.push(run());
        }
        let s = med(&mut v);
        let gbs = bytes as f64 * n as f64 / s / 1e9;
        eprintln!("{name} in_dim {in_dim:>5}: {:.4} ms/dispatch, {gbs:.1} GB/s", s * 1e3 / n as f64);
        rates.push((name, gbs));
    }
    let (q, f) = (rates[0].1, rates[1].1);
    let ratio = q / f;
    eprintln!("q5_K / f32 at matched bytes, both hoisted: {ratio:.3}");
    assert!(f >= 200.0, "the f32 arm reached only {f:.1} GB/s; the harness fix did not take");
    assert!(
        ratio > 0.02 && ratio <= 1.5,
        "q5_K / f32 is {ratio:.3}: outside the band where the two kernels are comparable at all"
    );
    eprintln!(
        "  PREDICTION q5_K / f32 <= 0.65: {}",
        if ratio <= 0.65 { "REALISED -- the pattern costs this much" } else { "UNREALISED -- the pattern is nearly free" }
    );
}

/// Is 205-211 GB/s a kernel ceiling, or a floor set by too little work per
/// dispatch?
///
/// Row 181 put q5_K at 205.6 and a dense f32 reader at 211.0 on the same bytes --
/// both well under the ~297 GB/s the campaign has quoted for the dense sites.
/// This scales the SAME f32 reader over out_dim 8192/16384/32768 at a fixed
/// in_dim, so bytes a dispatch go 46 / 92 / 184 MB with the kernel, the layout
/// and the addressing unchanged.
#[test]
fn the_reader_rate_is_priced_against_the_work_a_dispatch_carries() {
    let bridge = match V41Bridge::open() {
        Ok(b) => b,
        Err(e) => {
            eprintln!("no Metal bridge here: {e}");
            return;
        }
    };
    let in_dim = 1408u32;
    let n = 8usize;
    let med = |v: &mut Vec<f64>| {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 2]
    };
    let dev = bridge.device();
    let queue = dev.new_command_queue();
    let x = vec![0.01f32; in_dim as usize];
    let xbuf = dev.new_buffer_with_data(
        x.as_ptr() as *const _, (x.len() * 4) as u64, MTLResourceOptions::StorageModeShared,
    );
    let mut out: Vec<(u64, f64, f64)> = Vec::new();
    for out_dim in [8192u64, 16384, 32768] {
        let bytes = in_dim as u64 * 4 * out_dim;
        let w = vec![0x2bu8; bytes as usize];
        let wbuf = dev.new_buffer_with_data(
            w.as_ptr() as *const _, w.len() as u64, MTLResourceOptions::StorageModeShared,
        );
        let obuf = dev.new_buffer(out_dim * 4, MTLResourceOptions::StorageModeShared);
        let run = || -> f64 {
            let t0 = Instant::now();
            let mut cbs = Vec::new();
            for _ in 0..n {
                let cb = queue.new_command_buffer();
                bridge
                    .encode_plain_matvec_for_test(
                        &cb, &w, PlainWeight::F32, in_dim, out_dim as u32, &xbuf, &obuf,
                        Some((&wbuf, 0)),
                    )
                    .expect("encode");
                cb.commit();
                cbs.push(cb);
            }
            for cb in &cbs {
                cb.wait_until_completed();
            }
            t0.elapsed().as_secs_f64()
        };
        let _ = run();
        let mut v = Vec::new();
        for _ in 0..4 {
            v.push(run());
        }
        let s = med(&mut v);
        let gbs = bytes as f64 * n as f64 / s / 1e9;
        eprintln!("out_dim {out_dim:>6}: {} MB/dispatch, {gbs:.1} GB/s", bytes / 1_000_000);
        out.push((out_dim, bytes as f64, gbs));
    }
    let (g_first, g_last) = (out[0].2, out[2].2);
    eprintln!(
        "  rate at 46 MB {g_first:.1} -> at 184 MB {g_last:.1} GB/s ({:.2}x)",
        g_last / g_first
    );
    assert!(
        g_last > g_first * 1.15,
        "the rate is flat across a 4x working-set range ({g_first:.1} -> {g_last:.1} GB/s), so the \
         figure is a property of this machine's single-dispatch matvec and not of the workload size"
    );
}

/// Is the routed pair slow PER BYTE, or was it always compared at the wrong
/// size?
///
/// Rows 178/181 and round 17 established that a dense reader's own rate depends
/// on how many bytes a dispatch carries (211 GB/s at 46 MB, 271-333 at 92-184),
/// and every routed-versus-dense figure in the campaign was taken at a different
/// size. This runs the dense f32 reader at the PAIR's size -- 36.0 MB a
/// dispatch, 5632 B a row -- so the comparison is like-for-like at last.
#[test]
fn the_dense_reader_is_priced_at_the_routed_pairs_size() {
    let bridge = match V41Bridge::open() {
        Ok(b) => b,
        Err(e) => {
            eprintln!("no Metal bridge here: {e}");
            return;
        }
    };
    let in_dim = 1408u32;
    let out_dim = 6480u64; // 6480 * 5632 B = 36.50 MB, the pair's reading
    let n = 8usize;
    let med = |v: &mut Vec<f64>| {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 2]
    };
    let bytes = in_dim as u64 * 4 * out_dim;
    let dev = bridge.device();
    let queue = dev.new_command_queue();
    let w = vec![0x2bu8; bytes as usize];
    let x = vec![0.01f32; in_dim as usize];
    let wbuf = dev.new_buffer_with_data(
        w.as_ptr() as *const _, w.len() as u64, MTLResourceOptions::StorageModeShared,
    );
    let xbuf = dev.new_buffer_with_data(
        x.as_ptr() as *const _, (x.len() * 4) as u64, MTLResourceOptions::StorageModeShared,
    );
    let obuf = dev.new_buffer(out_dim * 4, MTLResourceOptions::StorageModeShared);
    let run = || -> f64 {
        let t0 = Instant::now();
        let mut cbs = Vec::new();
        for _ in 0..n {
            let cb = queue.new_command_buffer();
            bridge
                .encode_plain_matvec_for_test(
                    &cb, &w, PlainWeight::F32, in_dim, out_dim as u32, &xbuf, &obuf,
                    Some((&wbuf, 0)),
                )
                .expect("encode");
            cb.commit();
            cbs.push(cb);
        }
        for cb in &cbs {
            cb.wait_until_completed();
        }
        t0.elapsed().as_secs_f64()
    };
    let _ = run();
    let mut v = Vec::new();
    for _ in 0..6 {
        v.push(run());
    }
    let s = med(&mut v);
    let gbs = bytes as f64 * n as f64 / s / 1e9;
    eprintln!(
        "f32 at {} MB/dispatch (the pair's size): {gbs:.1} GB/s; the pair is 124.9 full / 265.9 load-only",
        bytes / 1_000_000
    );
    assert!(
        gbs > 150.0,
        "the dense reader reached only {gbs:.1} GB/s at the pair's size, so the comparison is \
         dominated by the small shape on both sides and settles nothing"
    );
}

// CRSI round 19 tried to sweep the pair's load-only arm over 46 / 92 / 184 MB the
// way row 17 swept the dense reader, to check whether row 182's 33% lead holds at
// other sizes. It could not: the only entry point that runs the pair is
// `routed_moe_slots6`, which allocates the output buffers, commits, WAITS and
// copies SIX of them back per call -- host work proportional to out_dim -- so the
// sweep read 9.3 / 5.8 / 5.4 GB/s, falling with size as the readback grew. That
// is a host measurement, not the kernel's. The variant was REMOVED.
//
// Answering it needs an encoder-level seam for the slots6 pair, the same kind
// `encode_plain_matvec_for_test` gave the plain matvecs in round 15.

// CRSI round 20 built `encode_slots6_pair_for_test` -- the seam round 19 lacked --
// and still could not sweep the pair's load path. Two attempts, both ~20 GB/s and
// both for host reasons rather than kernel ones:
//
//   1. StorageModePrivate buffers that were never written: the kernel faulted
//      every page in during the dispatch (the 0.78 GB/s vs 7.3-7.9 failure this
//      campaign already recorded for GPU-side faults).
//   2. Touched StorageModeShared buffers: the TEST then writes 207 MB of weights
//      before the first dispatch, at a host cost comparable to the measurement.
//
// The seam itself is correct and is kept -- it is the missing instrument for any
// future pair measurement. What is missing is a way to make 200+ MB resident
// without the host paying for it per arm, which is what the served path gets from
// a registered no-copy mapping over the model file. A test harness would need the
// same, or a small measured slice of a real export.

/// Round 20's blocker, solved: sweep the pair's load path over resident pages.
///
/// Round 20 built the encoder seam and still read ~20 GB/s, because a test cannot
/// make 200+ MB resident without the host paying for it -- private buffers fault
/// inside the kernel, shared ones are written by the host per arm. The served
/// path never has this problem: it registers the mmapped model file and carves
/// no-copy windows. This registers an anonymous mapping and does the same.
#[test]
fn the_pair_load_path_is_priced_over_registered_pages() {
    use ds4_metal::v41_bridge::{KernelSource, MoeSwigluWeightArgs, MulMvIdArgs};
    let bridge = match V41Bridge::open() {
        Ok(b) => b,
        Err(e) => {
            eprintln!("no Metal bridge here: {e}");
            return;
        }
    };
    let (in_dim, n_embd, used) = (8192u32, 5120u64, 6usize);
    let gate_row = (in_dim as u64 / 256) * 66;
    let med = |v: &mut Vec<f64>| {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 2]
    };
    let dev = bridge.device();
    let queue = dev.new_command_queue();
    let x = vec![0.01f32; in_dim as usize];
    let weights = vec![1.0f32 / 6.0; 6];
    bridge.force_one_kernel_source(
        "kernel_mul_mv_slots6_iq2_xxs_pair_swiglu_f32",
        Some(KernelSource::Ours),
    );
    bridge.set_slots6_pair_loadonly(true);
    // ONE mapping for every size and every slot: filling it once is the whole
    // point, and every byte the kernel reads was written exactly once, here.
    let largest = gate_row as usize * 32768 * 2 * used;
    let mut mapping = vec![0x2bu8; largest];
    unsafe { bridge.register_test_mapping(&mapping) };
    assert_eq!(bridge.registered_mappings(), 1, "the mapping did not register");
    let mut out: Vec<(u64, f64)> = Vec::new();
    for out_dim in [8192u64, 16384, 32768] {
        let gu = gate_row * out_dim;
        // Twelve disjoint windows: six gate, six up.
        let mut g = Vec::new();
        let mut u = Vec::new();
        for i in 0..used {
            let start = (i as u64 * gu) as usize;
            g.push(bridge.registered_window(&mapping[start..start + gu as usize]));
        }
        for i in 0..used {
            let start = ((used + i) as u64 * gu) as usize;
            u.push(bridge.registered_window(&mapping[start..start + gu as usize]));
        }
        let g: Vec<metal::Buffer> = g.into_iter().take(used).collect();
        let u: Vec<metal::Buffer> = u.into_iter().take(used).collect();
        assert_eq!((g.len(), u.len()), (used, used));
        let xbuf = dev.new_buffer_with_data(
            x.as_ptr() as *const _, (x.len() * 4) as u64, MTLResourceOptions::StorageModeShared,
        );
        let gbuf = dev.new_buffer(out_dim * 4 * used as u64, MTLResourceOptions::StorageModePrivate);
        let ubuf = dev.new_buffer(out_dim * 4 * used as u64, MTLResourceOptions::StorageModePrivate);
        let mbuf = dev.new_buffer(out_dim * 4 * used as u64, MTLResourceOptions::StorageModePrivate);
        let wbuf = dev.new_buffer_with_data(
            weights.as_ptr() as *const _, (weights.len() * 4) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let gate_args = MulMvIdArgs::routed(
            in_dim, out_dim as u32, 128, gate_row, gu, 1, used as u32, 1, 4,
        );
        let act = MoeSwigluWeightArgs {
            width: out_dim as u32,
            rows: used as u32,
            gate_row_stride: out_dim * 4,
            up_row_stride: out_dim * 4,
            mid_row_stride: out_dim * 4,
            weight_stride: 4,
            write_clamped: 0,
            clamp_value: 10.0,
        };
        let groups = (out_dim + 8 - 1) / 8;
        let run = || -> f64 {
            let t0 = Instant::now();
            let mut cbs = Vec::new();
            for _ in 0..4 {
                let cb = queue.new_command_buffer();
                bridge
                    .encode_slots6_pair_for_test(
                        &cb, &gate_args, &act, &g, &u, &xbuf, &gbuf, &ubuf, &mbuf, &wbuf,
                        groups, used as u64,
                    )
                    .expect("encode");
                cb.commit();
                cbs.push(cb);
            }
            for cb in &cbs {
                cb.wait_until_completed();
            }
            t0.elapsed().as_secs_f64()
        };
        let _ = run();
        let mut v = Vec::new();
        for _ in 0..4 {
            v.push(run());
        }
        let s = med(&mut v);
        let bytes = 2 * gu * used as u64;
        // `s` is the time for FOUR dispatches, each reading `bytes`, so the rate is
        // 4*bytes/s. The first version divided by 4 and under-reported by 16x.
        let per = bytes as f64 * 4.0 / s / 1e9;
        eprintln!("pair load-only out_dim {out_dim:>6}: {} MB, {per:.1} GB/s", bytes / 1_000_000);
        out.push((out_dim, per));
    }
    bridge.set_slots6_pair_loadonly(false);
    std::hint::black_box(&mut mapping);
    let (a, b) = (out[0].1, out[2].1);
    eprintln!("  pair load path {a:.1} -> {b:.1} GB/s ({:.2}x)", b / a);
    assert!(b > 100.0, "the pair read only {b:.1} GB/s -- the registered window was not taken");
}

/// The sum6's load path over registered pages, at three sizes.
///
/// Row 169 measured it once, at 23.22 MB (0.0507 ms, 458 GB/s), and rows 182-183
/// showed how badly a single-size number can mislead. This gives the sum6 the
/// treatment the pair just got: registered windows, the encoder seam, a sweep.
#[test]
fn the_sum6_load_path_is_priced_over_registered_pages() {
    use ds4_metal::v41_bridge::{KernelSource, MulMvIdArgs};
    let bridge = match V41Bridge::open() {
        Ok(b) => b,
        Err(e) => {
            eprintln!("no Metal bridge here: {e}");
            return;
        }
    };
    let (mid_dim, out_dim, used) = (8192u32, 5120u64, 6usize);
    // Q2_K down blocks are 84 B per 256 weights of MID_DIM.
    let down_row = (mid_dim as u64 / 256) * 84;
    let med = |v: &mut Vec<f64>| {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 2]
    };
    let dev = bridge.device();
    let queue = dev.new_command_queue();
    let mid = vec![0.01f32; mid_dim as usize * used];
    let weights = vec![1.0f32 / 6.0; 6];
    bridge.force_one_kernel_source(
        "kernel_mul_mv_slots6_q2_K_sum6_f32",
        Some(KernelSource::Ours),
    );
    bridge.set_slots6_sum6_loadonly(true);
    // Size the mapping for the LARGEST out_dim the sweep uses, not for the first
    // one: the first version sized it off `out_dim` (5120) and the second loop
    // iteration asked for twice the slice. Same defect as round 21's window
    // indexing, in a new test -- so it is fixed where it is made, not where it
    // showed.
    let largest = down_row as usize * 20480 * used;
    let mapping = vec![0x2bu8; largest];
    unsafe { bridge.register_test_mapping(&mapping) };
    assert_eq!(bridge.registered_mappings(), 1, "the mapping did not register");
    let mut out: Vec<(u64, f64)> = Vec::new();
    for od in [5120u64, 10240, 20480] {
        let dn = down_row * od;
        let slots: Vec<metal::Buffer> = (0..used)
            .map(|i| {
                let start = i * dn as usize;
                bridge.registered_window(&mapping[start..start + dn as usize])
            })
            .collect();
        let midbuf = dev.new_buffer_with_data(
            mid.as_ptr() as *const _, (mid.len() * 4) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let outbuf = dev.new_buffer(od * 4, MTLResourceOptions::StorageModePrivate);
        let wbuf = dev.new_buffer_with_data(
            weights.as_ptr() as *const _, (weights.len() * 4) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let down_args = MulMvIdArgs::routed(
            mid_dim, od as u32, 128, down_row, dn, used as u32, used as u32, 1, 4,
        );
        let groups = (od + 8 - 1) / 8;
        let run = || -> f64 {
            let t0 = Instant::now();
            let mut cbs = Vec::new();
            for _ in 0..4 {
                let cb = queue.new_command_buffer();
                bridge
                    .encode_slots6_sum6_for_test(
                        &cb, &down_args, &slots, &midbuf, &outbuf, groups, 1,
                    )
                    .expect("encode sum6");
                cb.commit();
                cbs.push(cb);
            }
            for cb in &cbs {
                cb.wait_until_completed();
            }
            t0.elapsed().as_secs_f64()
        };
        let _ = (wbuf, run());
        let mut v = Vec::new();
        for _ in 0..4 {
            v.push(run());
        }
        let s = med(&mut v);
        let bytes = dn * used as u64;
        let per = bytes as f64 * 4.0 / s / 1e9;
        eprintln!("sum6 load-only out_dim {od:>6}: {} MB, {per:.1} GB/s", bytes / 1_000_000);
        out.push((od, per));
    }
    bridge.set_slots6_sum6_loadonly(false);
    std::hint::black_box(&mapping);
    let (a, b) = (out[0].1, out[2].1);
    eprintln!("  sum6 load path {a:.1} -> {b:.1} GB/s ({:.2}x)", b / a);
    assert!(b > 100.0, "the sum6 read only {b:.1} GB/s -- the seam was not taken");
}

/// The sum6's ARITHMETIC share at the three sizes its load path was swept at.
///
/// Row 169 put the share at 72-75%, measured once at 23 MB; row 184 then showed
/// the load path is size-dependent (368 -> 508 GB/s over 82 -> 330 MB). The share
/// is `1 - t_loadonly / t_full` on the same registered windows, and both arms are
/// timed here at each size. Each arm owns the process for a whole block and the
/// blocks run A/B/B/A, because row 171 showed a short body measured in rotation
/// reads the pipeline state rather than the kernel.
///
/// Prediction, written before the first run (CRSI round 23): the full kernel is
/// arithmetic-bound, so its rate stays within 10% of ~128 GB/s at every size,
/// while the load path speeds up -- so the share RISES with size, from ~65-72% at
/// 82 MB to ~75-80% at 330 MB.
#[test]
fn the_sum6_arithmetic_share_is_priced_over_registered_pages() {
    sum6_share_sweep(&[(8192, 5120), (8192, 10240), (8192, 20480)], false);
}

/// The same split at the SERVED geometry and along K.
///
/// Row 185 swept out_dim at mid_dim 8192, but the served down tensor is
/// mid 2304 (n_ff_exp) by out 5120 -- 23.22 MB for six experts, the size row 169
/// priced at 72-75% by doubling. Here out_dim is held at 5120 and mid_dim is
/// 2304 / 4608 / 9216 (9 / 18 / 36 Q2_K blocks a row).
///
/// Prediction, written before the first run (CRSI round 24): at 2304 this harness
/// reads 60-75% -- row 169 within the instrument difference -- and the share FALLS
/// as K grows (more work per threadgroup amortises the per-group fixed cost),
/// reaching row 185's ~50% near mid 9216.
#[test]
fn the_sum6_arithmetic_share_is_priced_along_k_at_the_served_out_dim() {
    sum6_share_sweep(&[(2304, 5120), (4608, 5120), (9216, 5120)], false);
}

/// The served shape with the SLC taken out.
///
/// This box is an M1 Ultra: ~800 GB/s DRAM and a 96 MB system-level cache. The
/// hot sweep's load-only arm read 823-898 GB/s at 82 MB -- above DRAM -- so at
/// or under 96 MB the eight dispatches of a run re-read cache, not memory. The
/// served path never does that: a layer's experts are next read one token (40
/// layers, ~0.9 GB) later. Here each of the eight dispatches reads its OWN
/// window, 8 x 23 MB = 186 MB a run, so no dispatch finds its bytes in the SLC.
///
/// Prediction, written before the first run (CRSI round 25): the cold load-only
/// arm falls to <= ~400 GB/s at 2304 x 5120, the full arm moves much less, and the
/// share drops from the hot 70% to 45-60%.
#[test]
fn the_sum6_arithmetic_share_is_priced_cold_at_the_served_shape() {
    sum6_share_sweep(&[(2304, 5120), (4608, 5120)], true);
}

/// Lane balance along K at the served out_dim, cold.
///
/// Each thread walks `ib = ix; ib < nb; ib += 4`, so a row's Q2_K blocks are
/// split over four lane groups. The served mid 2304 is 9 blocks: 3/2/2/2, and the
/// longest group sets the time. 2048 (8 = 2/2/2/2) and 3072 (12 = 3/3/3/3)
/// bracket it.
///
/// Prediction, written before the first run (CRSI round 26): the full arm's time
/// at 2304 is within 10% of 3072's and 1.4-1.5x 2048's -- i.e. the served shape
/// pays for 12 blocks a row while carrying 9.
#[test]
fn the_sum6_lane_balance_is_priced_cold() {
    sum6_share_sweep(&[(2048, 5120), (2304, 5120), (3072, 5120)], true);
}

/// Does an idle gap before a submission put the GPU in its slow clock state?
///
/// Rows 186-188 saw ~1 ms command buffers land in two states (served-shape sum6
/// 0.093 vs 0.161 ms a dispatch, 1.73x) -- about the M1 Ultra GPU's high/low
/// frequency ratio. The served step idles the GPU between ~300 waited command
/// buffers. Here one command buffer of eight cold served-shape sum6 dispatches
/// follows a host sleep of 0 .. 50 ms, many times per gap, gaps interleaved.
///
/// Prediction, written before the first run (CRSI round 28): back-to-back (0 ms)
/// reads the fast state, ~0.09-0.10 ms a dispatch; gaps >= 5 ms read the slow
/// state, ~0.16 ms; the switch lies between 1 and 20 ms.
#[test]
fn the_gpu_clock_state_is_priced_against_idle_gaps() {
    use ds4_metal::v41_bridge::{KernelSource, MulMvIdArgs};
    let bridge = match V41Bridge::open() {
        Ok(b) => b,
        Err(e) => {
            eprintln!("no Metal bridge here: {e}");
            return;
        }
    };
    let (mid_dim, od, used, sets) = (2304u32, 5120u64, 6usize, 8usize);
    let reps: usize = std::env::var("DS4_BENCH_REPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(12);
    let dev = bridge.device();
    let queue = dev.new_command_queue();
    bridge.force_one_kernel_source("kernel_mul_mv_slots6_q2_K_sum6_f32", Some(KernelSource::Ours));
    bridge.set_slots6_sum6_loadonly(false);
    let down_row = (mid_dim as u64 / 256) * 84;
    let dn = down_row * od;
    let mapping = vec![0x2bu8; dn as usize * used * sets];
    unsafe { bridge.register_test_mapping(&mapping) };
    let slot_sets: Vec<Vec<metal::Buffer>> = (0..sets)
        .map(|k| {
            (0..used)
                .map(|i| {
                    let start = (k * used + i) * dn as usize;
                    bridge.registered_window(&mapping[start..start + dn as usize])
                })
                .collect()
        })
        .collect();
    let mid = vec![0.01f32; mid_dim as usize * used];
    let midbuf = dev.new_buffer_with_data(
        mid.as_ptr() as *const _, (mid.len() * 4) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    let outbuf = dev.new_buffer(od * 4, MTLResourceOptions::StorageModePrivate);
    let down_args = MulMvIdArgs::routed(
        mid_dim, od as u32, 128, down_row, dn, used as u32, used as u32, 1, 4,
    );
    let groups = (od + 8 - 1) / 8;
    let run = || -> f64 {
        let cb = queue.new_command_buffer();
        for j in 0..8 {
            bridge
                .encode_slots6_sum6_for_test(cb, &down_args, &slot_sets[j % sets], &midbuf, &outbuf, groups, 1)
                .expect("encode sum6");
        }
        cb.commit();
        cb.wait_until_completed();
        let (s, e) = unsafe {
            use objc::{msg_send, sel, sel_impl};
            let p: *mut objc::runtime::Object = std::mem::transmute(cb);
            let s: f64 = msg_send![p, GPUStartTime];
            let e: f64 = msg_send![p, GPUEndTime];
            (s, e)
        };
        (e - s) / 8.0 * 1e3
    };
    let gaps_ms = [0u64, 1, 2, 5, 10, 20, 50];
    let mut by_gap: Vec<Vec<f64>> = vec![Vec::new(); gaps_ms.len()];
    for _ in 0..3 {
        let _ = run();
    }
    for r in 0..reps {
        // Rotate the starting gap so no gap always follows the same predecessor.
        for k in 0..gaps_ms.len() {
            let g = (k + r) % gaps_ms.len();
            // A gap is measured as: settle in the fast state with a burst, then
            // idle for the gap, then the timed buffer.
            for _ in 0..4 {
                let _ = run();
            }
            std::thread::sleep(std::time::Duration::from_millis(gaps_ms[g]));
            by_gap[g].push(run());
        }
    }
    for (g, v) in gaps_ms.iter().zip(by_gap.iter_mut()) {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let slow = v.iter().filter(|t| **t > 0.13).count();
        eprintln!(
            "gap {g:>3} ms: min {:.4}  median {:.4}  max {:.4} ms/dispatch  slow-state {slow}/{}",
            v[0], v[v.len() / 2], v[v.len() - 1], v.len()
        );
    }
    // SUSTAINED LOAD (CRSI round 29). Prediction, written before the first run:
    // back-to-back buffers ramp the GPU into the fast state (~0.093 ms) within
    // <= 200 ms of continuous load, and it stays there.
    std::thread::sleep(std::time::Duration::from_millis(200));
    let t0 = Instant::now();
    let mut series: Vec<(f64, f64)> = Vec::new();
    while t0.elapsed().as_secs_f64() < 2.0 {
        let t = run();
        series.push((t0.elapsed().as_secs_f64() * 1e3, t));
    }
    let mut w = 0;
    while w < series.len() {
        let end = (w + 50).min(series.len());
        let mut v: Vec<f64> = series[w..end].iter().map(|x| x.1).collect();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let slow = v.iter().filter(|t| **t > 0.13).count();
        eprintln!(
            "sustained {:>7.1}-{:>7.1} ms: median {:.4} ms/dispatch  slow-state {slow}/{}",
            series[w].0, series[end - 1].0, v[v.len() / 2], v.len()
        );
        w = end;
    }
    std::hint::black_box(&mapping);
}

/// The served q5_K matvec against a dense f32 reader, COLD and on GPU timestamps.
///
/// Row 181 put q5_K at 0.974x a dense f32 reader at matched bytes, but on the
/// wall-clock harness rows 186/190 showed cannot be trusted, and re-reading one
/// buffer (so the 96 MB SLC was in play). Here each of the eight dispatches in
/// a command buffer reads its own window of one large buffer, at the two served
/// attention-output shapes, the arms run A/B/B/A in whole blocks inside one run,
/// and the time is GPUEndTime - GPUStartTime.
///
/// Prediction, written before the first run (CRSI round 30): q5_K / f32 >= 0.90
/// at both shapes (row 181 holds), and both read <= 300 GB/s -- well under the
/// 437-442 GB/s the sum6's cold load path reaches at a similar size (row 187),
/// so what limits the top site is the matvec frame, not the q5_K format.
#[test]
fn the_q5k_matvec_is_priced_cold_against_a_dense_reader() {
    let bridge = match V41Bridge::open() {
        Ok(b) => b,
        Err(e) => {
            eprintln!("no Metal bridge here: {e}");
            return;
        }
    };
    let block: usize = std::env::var("DS4_BENCH_REPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(8);
    let med = |v: &mut Vec<f64>| {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 2]
    };
    let dev = bridge.device();
    let queue = dev.new_command_queue();
    const WINDOWS: u64 = 8;
    for (q_in, out_dim) in [(4096u32, 8192u64), (8192, 5120)] {
        let f_in = q_in * 176 / 1024;
        let arms = [("q5_K", q_in, PlainWeight::Q5_K), ("f32 ", f_in, PlainWeight::F32)];
        let mut state = Vec::new();
        for &(name, in_dim, kind) in &arms {
            let bytes: u64 = match kind {
                PlainWeight::F32 => in_dim as u64 * 4 * out_dim,
                _ => (in_dim as u64 / 256) * 176 * out_dim,
            };
            let w = vec![0x2bu8; (bytes * WINDOWS) as usize];
            let wbuf = dev.new_buffer_with_data(
                w.as_ptr() as *const _, w.len() as u64, MTLResourceOptions::StorageModeShared,
            );
            let x = vec![0.01f32; in_dim as usize];
            let xbuf = dev.new_buffer_with_data(
                x.as_ptr() as *const _, (x.len() * 4) as u64, MTLResourceOptions::StorageModeShared,
            );
            let obuf = dev.new_buffer(out_dim * 4, MTLResourceOptions::StorageModeShared);
            state.push((name, in_dim, kind, bytes, w, wbuf, xbuf, obuf));
        }
        let run = |a: usize| -> f64 {
            let (_, in_dim, kind, bytes, ref w, ref wbuf, ref xbuf, ref obuf) = state[a];
            let cb = queue.new_command_buffer();
            for k in 0..WINDOWS {
                bridge
                    .encode_plain_matvec_for_test(
                        cb, &w[..bytes as usize], kind, in_dim, out_dim as u32, xbuf, obuf,
                        Some((wbuf, k * bytes)),
                    )
                    .expect("encode");
            }
            cb.commit();
            cb.wait_until_completed();
            let (s, e) = unsafe {
                use objc::{msg_send, sel, sel_impl};
                let p: *mut objc::runtime::Object = std::mem::transmute(cb);
                let s: f64 = msg_send![p, GPUStartTime];
                let e: f64 = msg_send![p, GPUEndTime];
                (s, e)
            };
            (e - s) / WINDOWS as f64
        };
        let mut t: [Vec<f64>; 2] = [Vec::new(), Vec::new()];
        for a in [0usize, 1, 1, 0] {
            let _ = run(a);
            for _ in 0..block {
                t[a].push(run(a));
            }
        }
        let mut gbs = [0f64; 2];
        for a in 0..2 {
            let s = med(&mut t[a]);
            gbs[a] = state[a].3 as f64 / s / 1e9;
            eprintln!(
                "cold {} in {:>5} out {out_dim:>5}: {:.1} MB  {:.4} ms/dispatch  {:.1} GB/s",
                state[a].0, state[a].1, state[a].3 as f64 / 1e6, s * 1e3, gbs[a]
            );
        }
        eprintln!("  q5_K / f32 at {q_in}x{out_dim}: {:.3}", gbs[0] / gbs[1]);
    }
}

/// The fast q5_K kernel's GEOMETRY re-priced, cold, on GPU timestamps.
///
/// Row 191 found the top site at ~272-276 GB/s against 437-442 for the sum6's
/// cold load path, and put the limit on the matvec frame. NSG=4 and NR0=1/4 on
/// the fast kernel are on the do-not-repeat list as "noise or worse", from served
/// rounds and wall clocks that rows 186/190 show cannot resolve a 1.5x clock
/// swing. A verbatim clone (`ds4_laguna_q5_K_matvec_fast_geom_f32`, constants
/// 607/608) runs every geometry; each is compared bit for bit with the SERVED
/// kernel and timed against it in the same run.
///
/// Prediction, written before the first run (CRSI round 31): every geometry is
/// bit-identical to the served kernel, and at least one with NSG*nr0 >= 8 is
/// >= 10% faster than (2,2) at both served shapes.
#[test]
fn the_q5k_fast_geometry_is_priced_cold() {
    let bridge = match V41Bridge::open() {
        Ok(b) => b,
        Err(e) => {
            eprintln!("no Metal bridge here: {e}");
            return;
        }
    };
    let block: usize = std::env::var("DS4_BENCH_REPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(6);
    let med = |v: &mut Vec<f64>| {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 2]
    };
    let dev = bridge.device();
    let queue = dev.new_command_queue();
    const WINDOWS: u64 = 8;
    // (nsg, nr0); None is the served kernel itself.
    let geoms: [Option<(i16, i16)>; 10] = [
        None, Some((2, 2)), Some((2, 1)), Some((2, 4)), Some((4, 1)), Some((4, 2)),
        Some((1, 4)), Some((4, 4)), Some((8, 1)), Some((2, 8)),
    ];
    let psos: Vec<metal::ComputePipelineState> = geoms
        .iter()
        .map(|g| match g {
            None => bridge.ours_pipeline("laguna_q5_K_matvec_fast_f32").expect("served q5_K"),
            Some((nsg, nr0)) => bridge
                .ours_specialised_for_test(
                    "laguna_q5_K_matvec_fast_geom_f32",
                    &[(607, *nsg), (608, *nr0)],
                )
                .expect("geometry clone"),
        })
        .collect();
    for (in_dim, out_dim) in [(4096u32, 8192u32), (8192, 5120)] {
        let row_bytes = (in_dim as u64 / 256) * 176;
        let bytes = row_bytes * out_dim as u64;
        // Pseudo-random blocks with a sane d / dmin, so the arithmetic is real.
        let mut w = vec![0u8; (bytes * WINDOWS) as usize];
        let mut s: u64 = 0x9E3779B97F4A7C15;
        for b in w.iter_mut() {
            s ^= s << 13; s ^= s >> 7; s ^= s << 17;
            *b = (s >> 24) as u8;
        }
        for blk in w.chunks_mut(176) {
            blk[0..2].copy_from_slice(&0x211fu16.to_le_bytes()); // d    ~ 0.0101
            blk[2..4].copy_from_slice(&0x1c00u16.to_le_bytes()); // dmin ~ 0.0039
        }
        let wbuf = dev.new_buffer_with_data(
            w.as_ptr() as *const _, w.len() as u64, MTLResourceOptions::StorageModeShared,
        );
        let x: Vec<f32> = (0..in_dim).map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.01).collect();
        let xbuf = dev.new_buffer_with_data(
            x.as_ptr() as *const _, (x.len() * 4) as u64, MTLResourceOptions::StorageModeShared,
        );
        let obuf = dev.new_buffer(out_dim as u64 * 4, MTLResourceOptions::StorageModeShared);
        let run = |gi: usize| -> (f64, Vec<u32>) {
            let (nsg, nr0) = geoms[gi].unwrap_or((2, 2));
            let cb = queue.new_command_buffer();
            for k in 0..WINDOWS {
                let enc = cb.new_compute_command_encoder();
                enc.set_compute_pipeline_state(&psos[gi]);
                enc.set_buffer(0, Some(&wbuf), k * bytes);
                enc.set_buffer(1, Some(&xbuf), 0);
                enc.set_buffer(2, Some(&obuf), 0);
                for (i, v) in [in_dim, out_dim, 1u32].iter().enumerate() {
                    enc.set_bytes((3 + i) as u64, 4, v as *const u32 as *const _);
                }
                enc.set_bytes(6, 8, &row_bytes as *const u64 as *const _);
                enc.set_bytes(7, 4, &out_dim as *const u32 as *const _);
                let rows = (nsg * nr0) as u64;
                let groups = (out_dim as u64 + rows - 1) / rows;
                enc.dispatch_thread_groups(MTLSize::new(groups, 1, 1), MTLSize::new(32 * nsg as u64, 1, 1));
                enc.end_encoding();
            }
            cb.commit();
            cb.wait_until_completed();
            let (s, e) = unsafe {
                use objc::{msg_send, sel, sel_impl};
                let p: *mut objc::runtime::Object = std::mem::transmute(cb);
                let s: f64 = msg_send![p, GPUStartTime];
                let e: f64 = msg_send![p, GPUEndTime];
                (s, e)
            };
            let o = unsafe { std::slice::from_raw_parts(obuf.contents() as *const u32, out_dim as usize) }.to_vec();
            ((e - s) / WINDOWS as f64, o)
        };
        let (_, served) = run(0);
        let mut t: Vec<Vec<f64>> = vec![Vec::new(); geoms.len()];
        let order: Vec<usize> = (0..geoms.len()).chain((0..geoms.len()).rev()).collect();
        let mut differ = vec![0usize; geoms.len()];
        for &gi in &order {
            let (_, o) = run(gi);
            differ[gi] = differ[gi].max(o.iter().zip(&served).filter(|(a, b)| a != b).count());
            for _ in 0..block {
                t[gi].push(run(gi).0);
            }
        }
        let base = med(&mut t[0].clone());
        for gi in 0..geoms.len() {
            let m = med(&mut t[gi]);
            let label = match geoms[gi] {
                None => "served ".to_string(),
                Some((a, b)) => format!("({a},{b})   "),
            };
            eprintln!(
                "q5_K {in_dim}x{out_dim} {label}: {:.4} ms  {:.1} GB/s  vs served {:.3}  differ {}/{}",
                m * 1e3, bytes as f64 / m / 1e9, m / base, differ[gi], out_dim
            );
        }
    }
}

fn sum6_share_sweep(shapes: &[(u32, u64)], rotate: bool) {
    use ds4_metal::v41_bridge::{KernelSource, MulMvIdArgs};
    let bridge = match V41Bridge::open() {
        Ok(b) => b,
        Err(e) => {
            eprintln!("no Metal bridge here: {e}");
            return;
        }
    };
    let used = 6usize;
    let block: usize = std::env::var("DS4_BENCH_REPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(4);
    let med = |v: &mut Vec<f64>| {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 2]
    };
    let dev = bridge.device();
    let queue = dev.new_command_queue();
    bridge.force_one_kernel_source(
        "kernel_mul_mv_slots6_q2_K_sum6_f32",
        Some(KernelSource::Ours),
    );
    // Size the one mapping for the largest shape in the sweep.
    let sets = if rotate { 8usize } else { 1 };
    let largest = shapes
        .iter()
        .map(|&(m, o)| (m as usize / 256) * 84 * o as usize * used * sets)
        .max()
        .unwrap();
    let mapping = vec![0x2bu8; largest];
    unsafe { bridge.register_test_mapping(&mapping) };
    assert_eq!(bridge.registered_mappings(), 1, "the mapping did not register");
    let mut shares = Vec::new();
    for &(mid_dim, od) in shapes {
        let down_row = (mid_dim as u64 / 256) * 84;
        let mid = vec![0.01f32; mid_dim as usize * used];
        let dn = down_row * od;
        // One set of six windows per dispatch slot; with `rotate` off every
        // slot is the same set, which is the hot measurement.
        let slot_sets: Vec<Vec<metal::Buffer>> = (0..sets)
            .map(|k| {
                (0..used)
                    .map(|i| {
                        let start = (k * used + i) * dn as usize;
                        bridge.registered_window(&mapping[start..start + dn as usize])
                    })
                    .collect()
            })
            .collect();
        let midbuf = dev.new_buffer_with_data(
            mid.as_ptr() as *const _, (mid.len() * 4) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let outbuf = dev.new_buffer(od * 4, MTLResourceOptions::StorageModePrivate);
        let down_args = MulMvIdArgs::routed(
            mid_dim, od as u32, 128, down_row, dn, used as u32, used as u32, 1, 4,
        );
        let groups = (od + 8 - 1) / 8;
        // GPU time, not wall: row 186 found the wall-clock version of this
        // closure (four command buffers, ~1-8 ms) read the 82 MB share as 26%
        // and 56% on the same binary. Eight dispatches go into ONE command
        // buffer and the run is charged GPUEndTime - GPUStartTime, which
        // excludes submit and wake.
        let run = |loadonly: bool| -> f64 {
            bridge.set_slots6_sum6_loadonly(loadonly);
            let cb = queue.new_command_buffer();
            for j in 0..8 {
                bridge
                    .encode_slots6_sum6_for_test(
                        cb, &down_args, &slot_sets[j % sets], &midbuf, &outbuf, groups, 1,
                    )
                    .expect("encode sum6");
            }
            cb.commit();
            cb.wait_until_completed();
            let (s, e) = unsafe {
                use objc::{msg_send, sel, sel_impl};
                let p: *mut objc::runtime::Object = std::mem::transmute(cb);
                let s: f64 = msg_send![p, GPUStartTime];
                let e: f64 = msg_send![p, GPUEndTime];
                (s, e)
            };
            assert!(e > s && s > 0.0, "no GPU timestamps on the command buffer");
            (e - s) / 2.0 // 8 dispatches, reported per the old 4-dispatch unit
        };
        let (mut full, mut load) = (Vec::new(), Vec::new());
        for arm in [false, true, true, false] {
            let _ = run(arm); // first call of a block pays the switch
            for _ in 0..block {
                let t = run(arm);
                if arm { load.push(t) } else { full.push(t) }
            }
        }
        let (tf, tl) = (med(&mut full), med(&mut load));
        let bytes = (dn * used as u64) as f64 * 4.0;
        let share = 1.0 - tl / tf;
        eprintln!(
            "sum6 {} mid {mid_dim:>5} out {od:>6}: {} MB  full {:.4} ms {:.1} GB/s  load-only {:.1} GB/s  arithmetic {:.1}%",
            if rotate { "cold" } else { "hot " },
            dn * used as u64 / 1_000_000,
            tf * 1e3 / 4.0,
            bytes / tf / 1e9,
            bytes / tl / 1e9,
            share * 100.0
        );
        shares.push(share);
    }
    bridge.set_slots6_sum6_loadonly(false);
    std::hint::black_box(&mapping);
    let line: Vec<String> = shares.iter().map(|s| format!("{:.1}%", s * 100.0)).collect();
    eprintln!("  sum6 arithmetic share {}", line.join(" -> "));
    assert!(shares.iter().all(|s| *s > 0.0), "load-only was not faster -- the constant did not bind");
}

#[test]
fn the_dequant_arithmetic_is_priced_against_the_loads() {
    let bridge = match V41Bridge::open() {
        Ok(b) => b,
        Err(e) => {
            eprintln!("no Metal bridge here: {e}");
            return;
        }
    };
    for (in_dim, out_dim, n) in [(4096u64, 1024u64, 320usize), (4096, 8192, 40)] {
        for kernel in [
            "laguna_q5_K_matvec_f32",
            "laguna_q5_K_matvec_loadonly_f32",
        ] {
            let sh = Shape { kernel, in_dim, out_dim };
            let (s, bytes) = price(&bridge, &sh, n);
            eprintln!(
                "{in_dim}x{out_dim} {kernel:<34} {:.1} GB/s ({:.3} ms/dispatch)",
                bytes as f64 * n as f64 / s / 1e9,
                s * 1e3 / n as f64
            );
        }
    }
}

/// llama.cpp's q5_K algebra against the shipped kernel: how much faster, and
/// how far apart are the numbers? Both are exact in the sense that matters if
/// the difference is below f32 noise; the pinned text gate decides the rest.
#[test]
fn the_llamacpp_style_q5_k_matvec_is_priced_against_the_shipped_one() {
    let bridge = match V41Bridge::open() {
        Ok(b) => b,
        Err(e) => {
            eprintln!("no Metal bridge here: {e}");
            return;
        }
    };
    let dev = bridge.device();
    let queue = dev.new_command_queue();
    let (in_dim, out_dim) = (4096u64, 8192u64);
    let rb = row_bytes(in_dim);
    let w = dev.new_buffer(out_dim * rb, MTLResourceOptions::StorageModeShared);
    let y = dev.new_buffer(in_dim * 4, MTLResourceOptions::StorageModeShared);
    let a = dev.new_buffer(out_dim * 4, MTLResourceOptions::StorageModeShared);
    let b = dev.new_buffer(out_dim * 4, MTLResourceOptions::StorageModeShared);
    unsafe {
        let p = w.contents() as *mut u8;
        for i in 0..(out_dim * rb) as usize {
            p.add(i).write(((i * 37 + 11) & 0xff) as u8);
        }
        let q = y.contents() as *mut f32;
        for i in 0..in_dim as usize {
            q.add(i).write(((i % 97) as f32 - 48.0) / 48.0);
        }
    }
    let mut run = |kernel: &str, out: &metal::Buffer| -> f64 {
        let pso = bridge.ours_pipeline(kernel).expect("q5_K kernel");
        let t0 = Instant::now();
        for _ in 0..40 {
            let cb = queue.new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&pso);
            enc.set_buffer(0, Some(&w), 0);
            enc.set_buffer(1, Some(&y), 0);
            enc.set_buffer(2, Some(out), 0);
            enc.set_bytes(3, 4, &(in_dim as u32) as *const u32 as *const _);
            enc.set_bytes(4, 4, &(out_dim as u32) as *const u32 as *const _);
            enc.set_bytes(5, 4, &1u32 as *const u32 as *const _);
            enc.set_bytes(6, 8, &rb as *const u64 as *const _);
            enc.dispatch_thread_groups(
                MTLSize::new(out_dim / (NSG * NR0), 1, 1),
                MTLSize::new(NSG * 32, 1, 1),
            );
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
        }
        t0.elapsed().as_secs_f64()
    };
    let base_s = run("laguna_q5_K_matvec_f32", &a);
    let fast_s = run("laguna_q5_K_matvec_fast_f32", &b);
    let bytes = (out_dim * rb) as f64;
    let (pa, pb) = unsafe {
        (
            std::slice::from_raw_parts(a.contents() as *const f32, out_dim as usize),
            std::slice::from_raw_parts(b.contents() as *const f32, out_dim as usize),
        )
    };
    let max_rel = pa
        .iter()
        .zip(pb)
        .map(|(x, y)| ((*x - *y).abs() / x.abs().max(1e-6)) as f64)
        .fold(0.0f64, f64::max);
    let over = pa
        .iter()
        .zip(pb)
        .filter(|(x, y)| (**x - **y).abs() > 1e-4 * x.abs().max(1.0))
        .count();
    eprintln!(
        "q5_K 4096x8192: shipped {:.1} GB/s ({:.3} ms) vs fast {:.1} GB/s ({:.3} ms) = {:.2}x; \
         max rel {:.2e}, {over} of {out_dim} rows beyond 1e-4",
        bytes * 40.0 / base_s / 1e9,
        base_s * 1e3 / 40.0,
        bytes * 40.0 / fast_s / 1e9,
        fast_s * 1e3 / 40.0,
        base_s / fast_s,
        max_rel,
    );
}

/// The fast (llama.cpp algebra) kernel in the grouped layout, against the
/// shipped eight-dispatch path: rate and numerical distance.
#[test]
fn the_fast_grouped_kernel_is_priced_against_the_eight_dispatches() {
    let bridge = match V41Bridge::open() {
        Ok(b) => b,
        Err(e) => {
            eprintln!("no Metal bridge here: {e}");
            return;
        }
    };
    let dev = bridge.device();
    let queue = dev.new_command_queue();
    let (in_dim, rank, groups) = (4096u64, 1024u64, 8u64);
    let out_dim = rank * groups;
    let rb = row_bytes(in_dim);
    let w = dev.new_buffer(out_dim * rb, MTLResourceOptions::StorageModeShared);
    let y = dev.new_buffer(groups * in_dim * 4, MTLResourceOptions::StorageModeShared);
    let a = dev.new_buffer(out_dim * 4, MTLResourceOptions::StorageModeShared);
    let b = dev.new_buffer(out_dim * 4, MTLResourceOptions::StorageModeShared);
    unsafe {
        let p = w.contents() as *mut u8;
        for i in 0..(out_dim * rb) as usize {
            p.add(i).write(((i * 37 + 11) & 0xff) as u8);
        }
        let q = y.contents() as *mut f32;
        for i in 0..(groups * in_dim) as usize {
            q.add(i).write(((i % 97) as f32 - 48.0) / 48.0);
        }
    }
    let legacy = bridge.ours_pipeline("laguna_q5_K_matvec_f32").expect("q5_K");
    let fast = bridge
        .ours_pipeline("laguna_q5_K_matvec_fast_f32")
        .expect("fast q5_K");
    let t0 = Instant::now();
    for _ in 0..40 {
        let cb = queue.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&legacy);
        enc.set_buffer(0, Some(&w), 0);
        for g in 0..groups {
            enc.set_buffer(1, Some(&y), g * in_dim * 4);
            enc.set_buffer(2, Some(&a), g * rank * 4);
            enc.set_bytes(3, 4, &(in_dim as u32) as *const u32 as *const _);
            enc.set_bytes(4, 4, &(rank as u32) as *const u32 as *const _);
            enc.set_bytes(5, 4, &1u32 as *const u32 as *const _);
            enc.set_bytes(6, 8, &rb as *const u64 as *const _);
            enc.dispatch_thread_groups(
                MTLSize::new(rank / (NSG * NR0), 1, 1),
                MTLSize::new(NSG * 32, 1, 1),
            );
        }
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();
    }
    let legacy_s = t0.elapsed().as_secs_f64();
    let t0 = Instant::now();
    for _ in 0..40 {
        let cb = queue.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&fast);
        enc.set_buffer(0, Some(&w), 0);
        enc.set_buffer(1, Some(&y), 0);
        enc.set_buffer(2, Some(&b), 0);
        enc.set_bytes(3, 4, &(in_dim as u32) as *const u32 as *const _);
        enc.set_bytes(4, 4, &(out_dim as u32) as *const u32 as *const _);
        enc.set_bytes(5, 4, &1u32 as *const u32 as *const _);
        enc.set_bytes(6, 8, &rb as *const u64 as *const _);
        enc.set_bytes(7, 4, &(rank as u32) as *const u32 as *const _);
        enc.dispatch_thread_groups(
            MTLSize::new(out_dim / (NSG * NR0), 1, 1),
            MTLSize::new(NSG * 32, 1, 1),
        );
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();
    }
    let fast_s = t0.elapsed().as_secs_f64();
    let (pa, pb) = unsafe {
        (
            std::slice::from_raw_parts(a.contents() as *const f32, out_dim as usize),
            std::slice::from_raw_parts(b.contents() as *const f32, out_dim as usize),
        )
    };
    let max_rel = pa
        .iter()
        .zip(pb)
        .map(|(x, y)| ((*x - *y).abs() / x.abs().max(1e-6)) as f64)
        .fold(0.0f64, f64::max);
    let bytes = (out_dim * rb) as f64;
    eprintln!(
        "grouped 4096x8192: eight {:.1} GB/s ({:.3} ms) vs fast-one {:.1} GB/s ({:.3} ms) = {:.2}x; \
         max rel {:.2e}",
        bytes * 40.0 / legacy_s / 1e9,
        legacy_s * 1e3 / 40.0,
        bytes * 40.0 / fast_s / 1e9,
        fast_s * 1e3 / 40.0,
        legacy_s / fast_s,
        max_rel,
    );
}

/// The submission round-trip the served census charges as `drain`: 146 command
/// buffers a token cost 45.4 ms of GPU-idle time, so ~0.31 ms each. Price an
/// EMPTY command buffer's commit+wait directly, and compare N submissions with
/// one wait against N submissions each waited.
#[test]
fn the_empty_submission_round_trip_is_priced() {
    let bridge = match V41Bridge::open() {
        Ok(b) => b,
        Err(e) => {
            eprintln!("no Metal bridge here: {e}");
            return;
        }
    };
    let queue = bridge.device().new_command_queue();
    const N: usize = 200;
    let t0 = Instant::now();
    for _ in 0..N {
        let cb = queue.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();
    }
    let waited = t0.elapsed().as_secs_f64();

    let t0 = Instant::now();
    for _ in 0..N {
        let cb = queue.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        enc.end_encoding();
        cb.commit();
    }
    let last = queue.new_command_buffer();
    last.commit();
    last.wait_until_completed();
    let batched = t0.elapsed().as_secs_f64();

    eprintln!(
        "empty cb: commit+wait {:.3} ms each, commit-only {:.3} ms each ({N} buffers)",
        waited * 1e3 / N as f64,
        batched * 1e3 / N as f64
    );
}
