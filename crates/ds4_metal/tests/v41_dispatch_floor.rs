//! What does one dispatch cost on this GPU, in the three shapes the V4.1 decode
//! step can take?
//!
//! The decode census says a token issues 2969 dispatches whose GPU windows sum
//! to 61 ms of a 184 ms step, so about 27 us a dispatch sits OUTSIDE the
//! device's own busy time. Three shapes could own that:
//!
//!   per_cb       one command buffer a dispatch, committed and waited
//!   per_encoder  one compute encoder a dispatch, all in ONE command buffer
//!   one_encoder  one compute encoder for all of them
//!
//! The engine is in the middle shape: chaining stages removed command buffers
//! (268 -> 146) and left every `encode_*` creating its own encoder. If the
//! middle and the last differ, sharing an encoder within a stage is a lever and
//! this test prices it; if they do not, the cost is the dispatch itself and the
//! only lever is issuing fewer.
//!
//! REPORTED AT EVERY N, deliberately. A floor harness here was
//! once quoted at the smallest figure it produces (2.86 us) and the price turned
//! out to vary 1.9x with the count, so a single number from one N is not a
//! price.
use ds4_metal::v41_bridge::V41Bridge;
use metal::{MTLResourceOptions, MTLSize};

fn micros(d: std::time::Duration) -> f64 {
    d.as_secs_f64() * 1e6
}

#[test]
fn the_dispatch_shapes_are_priced_at_several_counts() {
    let bridge = match V41Bridge::open() {
        Ok(b) => b,
        Err(e) => {
            eprintln!("no Metal bridge here: {e}");
            return;
        }
    };
    // The real rounds are over a stage's output width; 7168 floats is the
    // widest in this model, so the kernel does as much work as it ever does.
    const WIDTH: u64 = 7168;
    let pso = bridge.pipeline("kernel_dsv41_bf16_linear").expect("bf16 linear");
    let device = bridge.device();
    let queue = device.new_command_queue();
    let buf = device.new_buffer(WIDTH * 4, MTLResourceOptions::StorageModeShared);
    let grid = MTLSize::new((WIDTH + 1023) / 1024, 1, 1);
    let tg = MTLSize::new(256, 1, 1);

    let per_cb = |n: usize| {
        let started = std::time::Instant::now();
        for _ in 0..n {
            let cb = queue.new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&pso);
            enc.set_bytes(0, 8, &WIDTH as *const u64 as *const _);
            enc.set_buffer(1, Some(&buf), 0);
            enc.dispatch_thread_groups(grid, tg);
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
        }
        micros(started.elapsed()) / n as f64
    };
    let per_encoder = |n: usize| {
        let started = std::time::Instant::now();
        let cb = queue.new_command_buffer();
        for _ in 0..n {
            let enc = cb.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&pso);
            enc.set_bytes(0, 8, &WIDTH as *const u64 as *const _);
            enc.set_buffer(1, Some(&buf), 0);
            enc.dispatch_thread_groups(grid, tg);
            enc.end_encoding();
        }
        cb.commit();
        cb.wait_until_completed();
        micros(started.elapsed()) / n as f64
    };
    let one_encoder = |n: usize| {
        let started = std::time::Instant::now();
        let cb = queue.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&pso);
        enc.set_bytes(0, 8, &WIDTH as *const u64 as *const _);
        enc.set_buffer(1, Some(&buf), 0);
        for _ in 0..n {
            enc.dispatch_thread_groups(grid, tg);
        }
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        micros(started.elapsed()) / n as f64
    };

    // Warm the queue and the pipeline before any arm is read.
    per_cb(8);
    per_encoder(8);
    one_encoder(8);

    println!("us a dispatch, median of 3, order counterbalanced within each N:");
    println!("{:>6} {:>12} {:>12} {:>12}", "N", "per_cb", "per_encoder", "one_encoder");
    for n in [150usize, 300, 600, 1200] {
        let mut a = Vec::new();
        let mut b = Vec::new();
        let mut c = Vec::new();
        // A,B,C then C,B,A then A,B,C: no arm always runs first at a given N.
        a.push(per_cb(n));
        b.push(per_encoder(n));
        c.push(one_encoder(n));
        c.push(one_encoder(n));
        b.push(per_encoder(n));
        a.push(per_cb(n));
        a.push(per_cb(n));
        b.push(per_encoder(n));
        c.push(one_encoder(n));
        let med = |mut v: Vec<f64>| {
            v.sort_by(|x, y| x.partial_cmp(y).unwrap());
            v[v.len() / 2]
        };
        println!(
            "{n:>6} {:>12.2} {:>12.2} {:>12.2}",
            med(a),
            med(b),
            med(c)
        );
    }
    // The decode step's own population, so the reader does not have to hold it
    // in their head: 2969 dispatches a token.
    println!("x 2969 dispatches a token, so 1 us a dispatch is 3.0 ms a token");
}
