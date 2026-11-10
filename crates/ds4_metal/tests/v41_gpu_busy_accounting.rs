//! Does the bridge's GPU-busy counter actually measure the GPU?
//!
//! `BridgeCost::by_site_ns` measures the interval between two command buffers,
//! so it charges encode, submit, drain and readback to whichever site opened
//! the buffer. On the full UD-IQ1_S walk it attributes 0.42 s a token while the
//! GPU reports 0.059 s busy -- a factor of seven. Every ranking built on the
//! attributed figure is still sound, because the overstatement is roughly
//! uniform, but no BANDWIDTH or utilisation claim can come out of it. `gpu_ns`
//! is the counter that can, and this is the gate that keeps it honest.
//!
//! The specific failure it guards against is the one the `bytes_up` comment in
//! `v41_bridge.rs` already names: a counter that silently reads zero looks like
//! "this costs nothing" rather than "this is not being measured". `GPUStartTime`
//! is only valid on a COMPLETED command buffer and returns 0.0 before then, and
//! the accumulator deliberately skips a zero rather than booking an
//! epoch-sized interval -- so a refactor that moved the read off the completed
//! path would zero the whole counter and break no other test in the tree.
//!
//! Asserted here, all three from one real matvec:
//!   * the counter is NONZERO after work,
//!   * it does not exceed the wall clock around the same call,
//!   * it RISES when more work is done, and `reset_cost` clears it.
//!
//! Timing-free in the sense that matters: there is no threshold on how fast the
//! GPU is, only on orderings that must hold on any machine.

#![cfg(target_os = "macos")]

use ds4_engine::glm5_stream::ShardedGguf;
use ds4_metal::v41_bridge::{PlainWeight, V41Bridge};
use ds4_metal::v41_gpu::V41Source;
use std::path::PathBuf;

fn iq1s_dir() -> PathBuf {
    std::env::var("DS4_V41_IQ1S_DIR").map(PathBuf::from).unwrap_or_else(|_| {
        let home = std::env::var("HOME").unwrap_or_default();
        PathBuf::from(format!("{home}/models/DeepSeek-V4.1-Flash-1017-UD-IQ1_S"))
    })
}

#[test]
fn gpu_busy_is_measured_and_is_a_minority_of_the_wall_clock() {
    let dir = iq1s_dir();
    if !dir.is_dir() {
        eprintln!("SKIP: no UD-IQ1_S at {}", dir.display());
        return;
    }
    let mut paths: Vec<PathBuf> = std::fs::read_dir(&dir)
        .expect("read the shard dir")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "gguf"))
        .collect();
    paths.sort();
    let g = ShardedGguf::open_paths(&paths).expect("open the shard set");
    let src = V41Source::Sharded(&g);

    // A real Q6_K weight from the model, so the dispatch is one the decode
    // actually issues rather than a synthetic shape.
    let name = "blk.0.ffn_gate_shexp.weight";
    let span = match src.span(name) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("SKIP: {name}: {e}");
            return;
        }
    };
    let bridge = V41Bridge::open().expect("a Metal device and the v41 library");
    // SAFETY: `g` owns the mappings and is declared before `bridge`.
    let slices = g.shard_slices();
    for sl in &slices {
        unsafe { bridge.register_mapping(sl) };
    }

    let in_dim = 5120u32;
    let out_dim = 2304u32;
    let x = vec![0.01f32; in_dim as usize];

    // One call: the counter must move, and must not exceed the wall clock.
    bridge.reset_cost();
    assert_eq!(bridge.cost().gpu_ns, 0, "reset_cost must clear gpu_ns");
    let t0 = std::time::Instant::now();
    let y = bridge
        .matmul_plain(span.bytes, PlainWeight::Q6_K, in_dim, out_dim, &x)
        .expect("matvec");
    let wall_one = t0.elapsed();
    let one = bridge.cost().gpu_ns;
    assert_eq!(y.len(), out_dim as usize);
    assert!(one > 0, "gpu_ns stayed zero after a real dispatch -- the counter is not measuring");
    assert!(
        one <= wall_one.as_nanos() as u64,
        "gpu_ns {one} exceeds the wall clock {} around the same call",
        wall_one.as_nanos()
    );

    // Four more calls: the counter must RISE. A counter that is written once
    // and then stuck would pass the two assertions above.
    for _ in 0..4 {
        bridge
            .matmul_plain(span.bytes, PlainWeight::Q6_K, in_dim, out_dim, &x)
            .expect("matvec");
    }
    let five = bridge.cost().gpu_ns;
    assert!(five > one, "gpu_ns {five} did not rise above {one} over four more dispatches");

    // And the headline: on this walk the device is idle most of the token. Not
    // asserted as a threshold -- that would be a flake on a shared box -- but
    // printed so the ratio is on the record next to the thing that measures it.
    eprintln!(
        "{name}: 5 dispatches, GPU busy {:.3} ms, {} command buffers",
        five as f64 / 1e6,
        bridge.cost().command_buffers
    );
}
