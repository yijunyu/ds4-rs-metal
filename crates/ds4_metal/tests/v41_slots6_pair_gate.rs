//! Does our slots6 IQ2_XXS pair kernel reproduce antirez's, and is it faster?
//!
//! Row 160 found the served routed MoE binds six experts as six (buffer, offset)
//! pairs and runs upstream's `slots6` pair and sum6, with **no `ds4_`
//! implementation of either** -- so there was nothing to A/B and no lever. This
//! wires and gates the pair half.
//!
//! Two things have to hold, in this order:
//!
//! 1. **Bit identity.** The kernel is the `_id_` body with the expert base taken
//!    from the bound pointer instead of `id * nb02`. If any term moved, the
//!    logits move, and a faster kernel that computes something else is not a
//!    result.
//! 2. **That the arm actually swapped.** `force_one_kernel_source` is the runtime
//!    switch; a run where it silently fell back is control against control. The
//!    probe asserts `source_for` reports `Ours` rather than trusting the call.
//!
//! Two sessions on one runner, fed the same token, because two sessions agree
//! bit-for-bit when nothing differs (verified as the null arm in
//! `v41_selective_defer`).

use ds4_metal::v41_bridge::{KernelSource, V41Bridge};
use ds4_metal::v41_runner::{V41DecodeRunner, V41DecodeSession};
use std::path::PathBuf;

const PAIR: &str = "kernel_mul_mv_slots6_iq2_xxs_pair_swiglu_f32";

fn export_dir() -> PathBuf {
    std::env::var("DS4_V41_IQ1S_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("/Volumes/Data/coder/IQ2_XXS"))
}

fn run(bridge: &V41Bridge, s: &mut V41DecodeSession, token: i32, src: KernelSource) -> (Vec<f32>, f64, f64) {
    bridge.force_one_kernel_source(PAIR, Some(src));
    assert_eq!(
        bridge.source_for(PAIR), src,
        "the switch did not take: source_for reports a different library, so this arm would \
         silently be the control"
    );
    bridge.reset_cost();
    let t0 = std::time::Instant::now();
    let out = s.step(token).unwrap_or_else(|e| panic!("step {src:?}: {e}")).to_vec();
    let wall = t0.elapsed().as_secs_f64() * 1e3;
    bridge.close_cost();
    let gpu = bridge.cost().gpu_ns as f64 / 1e6;
    (out, gpu, wall)
}

#[test]
fn our_slots6_pair_kernel_matches_and_is_priced() {
    let dir = export_dir();
    if !dir.is_dir() {
        eprintln!("SKIP: no export at {}", dir.display());
        return;
    }
    let Ok(runner) = V41DecodeRunner::open(&dir) else {
        eprintln!("SKIP: no bridge");
        return;
    };
    let bridge = runner.bridge();
    let Ok(mut a) = V41DecodeSession::new(&runner) else {
        eprintln!("SKIP: no session");
        return;
    };
    let Ok(mut b) = V41DecodeSession::new(&runner) else {
        eprintln!("SKIP: no second session");
        return;
    };
    for t in [100i32, 107, 114] {
        let _ = a.step(t);
        let _ = b.step(t);
    }

    println!();
    println!("  {:>4}  {:>9}  {:>8}  {:>9}  {:>8}", "pos", "differs", "his GPU", "our GPU", "of 129280");
    println!("  {:>4}  {:>9}  {:>8}  {:>9}  {:>8}", "----", "---------", "--------", "---------", "--------");

    let mut worst = 0usize;
    let mut his: Vec<f64> = Vec::new();
    let mut ours: Vec<f64> = Vec::new();
    for k in 0..4 {
        let tok = 115 + k as i32;
        // Both sessions consume the SAME token, so their states stay in step and
        // the logits are comparable. Order alternates so neither library always
        // runs second on this loaded host.
        let (h, o) = if k % 2 == 0 {
            let h = run(bridge, &mut a, tok, KernelSource::Antirez);
            let o = run(bridge, &mut b, tok, KernelSource::Ours);
            (h, o)
        } else {
            let o = run(bridge, &mut b, tok, KernelSource::Ours);
            let h = run(bridge, &mut a, tok, KernelSource::Antirez);
            (h, o)
        };
        let d = h.0.iter().zip(o.0.iter()).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
        worst = worst.max(d);
        his.push(h.1);
        ours.push(o.1);
        println!("  {k:>4}  {d:>9}  {:>8.1}  {:>9.1}  {:>8}", h.1, o.1, h.0.len());
    }
    println!();
    let med = |v: &mut Vec<f64>| {
        v.sort_by(|x, y| x.partial_cmp(y).unwrap());
        v[v.len() / 2]
    };
    let hm = med(&mut his);
    let om = med(&mut ours);
    println!("  median GPU: his {hm:.1} ms, ours {om:.1} ms, ratio {:.3}x", om / hm);
    println!();

    assert_eq!(worst, 0, "{worst} logits differ between the two libraries: our slots6 pair kernel is not the `_id_` body with the expert base re-based, so it must not be wired");
}
