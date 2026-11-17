//! What do the V4.1 Q5_K attention projections stream at when they are DEFERRED
//! into one command buffer, as production does — not one commit-and-wait each?
//!
//! Rows 132-134 left this open. `v41_q5k_microbench` reports 7.8-63.5 GB/s, but
//! its harness commits and waits per dispatch, so those are latencies, not
//! bandwidths — the same defect `streaming_bw2`'s own header records finding and
//! fixing on its predecessor ("252 round-trips -> 24 GB/s = dispatch latency, not
//! bandwidth"). And `streaming_bw2` measures Q4_K on Qwen3-4B shapes, not this
//! export's Q5_K attention projections.
//!
//! So the question this answers is the one row 134 says decides whether the
//! target needs a better kernel or different arithmetic: **on the real shapes,
//! deferred, what rate does this codebase's Q5_K matvec reach?**
//!
//! Production's own structure: `decode_step_batch` opens one command buffer per
//! layer and encodes the projections into it before a single commit and wait.
//! This builds exactly that shape over 40 layers' worth of the two largest
//! attention projections and measures the aggregate.
//!
//! Run: cargo test --release -p ds4_metal --test v41_q5k_deferred_stream -- --nocapture

use ds4_metal::v41_bridge::V41Bridge;
use metal::{MTLResourceOptions, MTLSize};
use std::time::Instant;

const Q5K_BLOCK_BYTES: u64 = 176;
const QK_K: u64 = 256;
const NSG: u64 = 2;
const NR0: u64 = 2;

/// The Coder export's two largest attention projections, per layer, and their
/// count across the model. Read from the export's own tensor table:
///   blk.N.attn_output_b.weight  Q5_K [8192, 5120]  x40   28.8 MB each
///   blk.N.attn_q_b.weight       Q5_K [1280, 32768] x40   28.8 MB each
const SHAPES: [(&str, u64, u64); 2] = [
    ("attn_output_b", 8192, 5120),
    ("attn_q_b", 1280, 32768),
];
const LAYERS: usize = 40;

fn row_bytes(in_dim: u64) -> u64 {
    (in_dim / QK_K) * Q5K_BLOCK_BYTES
}

fn fill(buf: &metal::Buffer, len: usize) {
    unsafe {
        let p = buf.contents() as *mut u8;
        for i in 0..len {
            p.add(i).write(((i * 37 + 11) & 0xff) as u8);
        }
    }
}

/// One pass: encode every projection of every layer into ONE command buffer,
/// commit once, wait once. Returns (seconds, bytes streamed).
fn deferred_pass(bridge: &V41Bridge, weights: &[metal::Buffer], xs: &[metal::Buffer], outs: &[metal::Buffer]) -> (f64, u64) {
    let pso = bridge.ours_pipeline("laguna_q5_K_matvec_fast_f32").expect("q5_K");
    let dev = bridge.device();
    let queue = dev.new_command_queue();
    let t0 = Instant::now();
    let cb = queue.new_command_buffer();
    let mut bytes = 0u64;
    for (i, (_, in_dim, out_dim)) in SHAPES.iter().enumerate() {
        let rb = row_bytes(*in_dim);
        let groups = (out_dim + NSG * NR0 - 1) / (NSG * NR0);
        for layer in 0..LAYERS {
            let k = i * LAYERS + layer;
            let enc = cb.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&pso);
            enc.set_buffer(0, Some(&weights[k]), 0);
            enc.set_buffer(1, Some(&xs[i]), 0);
            enc.set_buffer(2, Some(&outs[i]), 0);
            enc.set_bytes(3, 4, in_dim as *const u64 as *const _);
            enc.set_bytes(4, 4, out_dim as *const u64 as *const _);
            enc.set_bytes(5, 4, &1u32 as *const u32 as *const _);
            enc.set_bytes(6, 8, &rb as *const u64 as *const _);
            enc.set_bytes(7, 4, out_dim as *const u64 as *const _);
            enc.dispatch_thread_groups(
                MTLSize::new(groups, 1, 1),
                MTLSize::new(NSG * 32, 1, 1),
            );
            enc.end_encoding();
            bytes += out_dim * rb;
        }
    }
    cb.commit();
    cb.wait_until_completed();
    (t0.elapsed().as_secs_f64(), bytes)
}

#[test]
fn the_v41_q5k_attention_projections_stream_when_deferred() {
    let bridge = match V41Bridge::open() {
        Ok(b) => b,
        Err(e) => {
            eprintln!("no Metal bridge here: {e}");
            return;
        }
    };
    let dev = bridge.device();
    let shared = MTLResourceOptions::StorageModeShared;

    // One weight buffer per (shape, layer) so the pass streams DISTINCT tensors,
    // which is the decode pattern. Reusing one buffer would stay cache-resident
    // and measure the wrong thing.
    let mut weights: Vec<metal::Buffer> = Vec::new();
    let mut xs: Vec<metal::Buffer> = Vec::new();
    let mut outs: Vec<metal::Buffer> = Vec::new();
    for (_, in_dim, out_dim) in SHAPES.iter() {
        let rb = row_bytes(*in_dim);
        for _ in 0..LAYERS {
            let w = dev.new_buffer(out_dim * rb, shared);
            fill(&w, (out_dim * rb) as usize);
            weights.push(w);
        }
        xs.push(dev.new_buffer(in_dim * 4, shared));
        outs.push(dev.new_buffer(out_dim * 4, shared));
    }

    // Warm up so the first pass is not charged for pipeline or page setup.
    let _ = deferred_pass(&bridge, &weights, &xs, &outs);

    let mut rates: Vec<f64> = Vec::new();
    let mut bytes_one = 0u64;
    for _ in 0..7 {
        let (s, bytes) = deferred_pass(&bridge, &weights, &xs, &outs);
        bytes_one = bytes;
        rates.push(bytes as f64 / s / 1e9);
    }
    rates.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median = rates[rates.len() / 2];
    let best = *rates.last().unwrap();

    println!();
    println!("V4.1 Q5_K attention projections, {} layers x {} tensors, DEFERRED into one cb", LAYERS, SHAPES.len());
    println!("  streamed per pass   {:.1} MB across {} dispatches", bytes_one as f64 / 1e6, LAYERS * SHAPES.len());
    println!("  median              {:.1} GB/s", median);
    println!("  best of 7           {:.1} GB/s", best);
    println!("  spread              {:.1} - {:.1} GB/s", rates[0], *rates.last().unwrap());
    println!();
    println!("  for reference: streaming_bw2 on distinct Q4_K = 125.4 GB/s");
    println!("                 llama.cpp, same access class     = ~290 GB/s");
    println!("                 this export's served GPU-busy rate = 96 GB/s");
    println!();

    assert!(
        median > 0.0 && bytes_one > 0,
        "the pass streamed nothing, so the rate is meaningless"
    );
}

/// The rate as a function of how many dispatches share one command buffer.
///
/// Row 135 measured 80 dispatches in ONE cb at 255.5 GB/s; row 133 measured one
/// per cb and saw 14-63 GB/s. The served path sits at **16.2 per cb** (151
/// command buffers, 2465 dispatches a token, round 68), which is far closer to
/// the one-per-cb end. This sweeps the intermediate values on the same weights
/// and the same kernel, so the curve is what decides whether the served path is
/// in a collapse region or already on the plateau.
///
/// Every arm streams the SAME 2.31 GB, so the byte count cannot confound it.
#[test]
fn the_stream_rate_as_a_function_of_dispatches_per_command_buffer() {
    let bridge = match V41Bridge::open() {
        Ok(b) => b,
        Err(e) => {
            eprintln!("no Metal bridge here: {e}");
            return;
        }
    };
    let dev = bridge.device();
    let shared = MTLResourceOptions::StorageModeShared;
    let pso = bridge.ours_pipeline("laguna_q5_K_matvec_fast_f32").expect("q5_K");
    let queue = dev.new_command_queue();

    let mut weights: Vec<metal::Buffer> = Vec::new();
    let mut xs: Vec<metal::Buffer> = Vec::new();
    let mut outs: Vec<metal::Buffer> = Vec::new();
    for (_, in_dim, out_dim) in SHAPES.iter() {
        let rb = row_bytes(*in_dim);
        for _ in 0..LAYERS {
            let w = dev.new_buffer(out_dim * rb, shared);
            fill(&w, (out_dim * rb) as usize);
            weights.push(w);
        }
        xs.push(dev.new_buffer(in_dim * 4, shared));
        outs.push(dev.new_buffer(out_dim * 4, shared));
    }

    // `per_cb` dispatches per command buffer. 80 total dispatches, so per_cb
    // must divide 80 for a clean split; the values below all do.
    let run = |per_cb: usize| -> (f64, u64) {
        let t0 = Instant::now();
        let mut bytes = 0u64;
        let mut done = 0usize;
        while done < LAYERS * SHAPES.len() {
            let cb = queue.new_command_buffer();
            for _ in 0..per_cb.min(LAYERS * SHAPES.len() - done) {
                let k = done;
                let i = k / LAYERS;
                let (_, in_dim, out_dim) = SHAPES[i];
                let rb = row_bytes(in_dim);
                let groups = (out_dim + NSG * NR0 - 1) / (NSG * NR0);
                let enc = cb.new_compute_command_encoder();
                enc.set_compute_pipeline_state(&pso);
                enc.set_buffer(0, Some(&weights[k]), 0);
                enc.set_buffer(1, Some(&xs[i]), 0);
                enc.set_buffer(2, Some(&outs[i]), 0);
                enc.set_bytes(3, 4, &(in_dim as u32) as *const u32 as *const _);
                enc.set_bytes(4, 4, &(out_dim as u32) as *const u32 as *const _);
                enc.set_bytes(5, 4, &1u32 as *const u32 as *const _);
                enc.set_bytes(6, 8, &rb as *const u64 as *const _);
                enc.set_bytes(7, 4, &(out_dim as u32) as *const u32 as *const _);
                enc.dispatch_thread_groups(
                    MTLSize::new(groups, 1, 1),
                    MTLSize::new(NSG * 32, 1, 1),
                );
                enc.end_encoding();
                bytes += out_dim * rb;
                done += 1;
            }
            cb.commit();
            cb.wait_until_completed();
        }
        (t0.elapsed().as_secs_f64(), bytes)
    };

    println!();
    println!("Q5_K attention projections, same 2.31 GB, by dispatches per command buffer");
    println!();
    // FORCE RESIDENCY, and say why. The 2.31 GB of weights live in a machine
    // whose swap is nearly full (10.4 of 11.2 GiB used, 37% free). Repeating a
    // pass can therefore measure page reclamation rather than streaming: the
    // same 80-per-cb test read 184.5, 251.3 and 394.1 GB/s in three runs, a 2.1x
    // spread that no kernel change explains. Touching every buffer first makes
    // the pages resident, so the number that follows is the kernel's.
    for w in weights.iter() {
        unsafe {
            let p = w.contents() as *const u8;
            let mut acc = 0u8;
            let mut i = 0usize;
            while i < w.length() as usize {
                acc = acc.wrapping_add(*p.add(i));
                i += 4096;
            }
            std::hint::black_box(acc);
        }
    }
    println!("  (weights touched resident before each arm)");
    println!("  {:>6}  {:>8}  {:>12}  {:>10}", "per cb", "cbs", "median GB/s", "vs 1-per");
    println!("  {:>6}  {:>8}  {:>12}  {:>10}", "------", "---", "-----------", "--------");

    let mut base: Option<f64> = None;
    for &per_cb in &[80usize, 40, 20, 16, 10, 8, 5, 4, 2, 1] {
        // Residency per arm, before the warm pass and again before each repeat:
        // the point of this test is the kernel's rate, not the page cache's.
        let touch = || {
            for w in weights.iter() {
                unsafe {
                    let p = w.contents() as *const u8;
                    let mut acc = 0u8;
                    let mut i = 0usize;
                    while i < w.length() as usize {
                        acc = acc.wrapping_add(*p.add(i));
                        i += 4096;
                    }
                    std::hint::black_box(acc);
                }
            }
        };
        touch();
        let _ = run(per_cb); // warm
        let mut rates: Vec<f64> = (0..5)
            .map(|_| {
                touch();
                let (s, b) = run(per_cb);
                b as f64 / s / 1e9
            })
            .collect();
        rates.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med = rates[rates.len() / 2];
        if base.is_none() {
            base = Some(med);
        }
        let cbs = (LAYERS * SHAPES.len()).div_ceil(per_cb);
        println!(
            "  {:>6}  {:>8}  {:>12.1}  {:>9.1}x   {:.1}-{:.1}",
            per_cb,
            cbs,
            med,
            med / base.unwrap(),
            rates[0],
            rates[rates.len() - 1]
        );
    }
    println!();
    println!("  production sits at 16.2 per cb (151 cbs, 2465 dispatches a token)");
    println!("  the last column is the spread across the 5 repeats per row");
    println!();
}
