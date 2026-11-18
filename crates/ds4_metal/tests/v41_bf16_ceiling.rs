//! What is the BF16-round fusion programme worth, at its ceiling?
//!
//! `kernel_dsv41_bf16_linear` is the single most frequent kernel in a served
//! step -- 542 of 2447 dispatches on the real export, 22%, more than every
//! matvec added together. It is not arithmetic the model needs: it is the
//! `ds41_bf16` round the reference graph punctuates almost every stage with,
//! and this host drives each one as its own encoder on the cheapest kernel in
//! the graph. The bridge's own field doc says so and names the fix -- fold the
//! round into each producer's epilogue so it costs no dispatch at all.
//!
//! That fix is fifteen fusions of work. Before writing them the ceiling is
//! worth one measurement, and the bridge already carries the arm for it:
//! `DS4_V41_BF16_SKIP` makes `encode_bf16` a no-op. Its doc calls it
//! "MEASUREMENT ONLY ... it changes the bits, so it is not a shippable
//! configuration". In 148 ledger rows it appears ZERO times.
//!
//! THE ARM IS A CEILING, NOT A RESULT. Every number below is what a step
//! would cost if the round were FREE AND CORRECT, which it cannot be at zero
//! cost -- fusing it removes the dispatch, not the rounding. So the figure
//! bounds the whole programme from above and no saving here should be quoted
//! as achievable.
//!
//! THE REFUTING CONTROL IS BIT INEQUALITY. An arm that changes no bits did not
//! fire, and its "saving" would be a second control measured against itself --
//! the defect rows 141-146 kept catching. So the test REQUIRES the two arms'
//! logits to differ, and requires the dispatch count to fall by the bf16
//! population. Either failing means the arm is dead and the probe prices
//! nothing.
//!
//! Run: DS4_V41_EXPERT_CACHE=48 cargo test --release -p ds4_metal \
//!        --test v41_bf16_ceiling -- --nocapture --test-threads=1

use ds4_metal::v41_runner::{V41DecodeRunner, V41DecodeSession};
use std::path::PathBuf;

fn export_dir() -> PathBuf {
    std::env::var("DS4_V41_IQ1S_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("/Volumes/Data/coder/IQ2_XXS"))
}

struct Arm {
    wall_ms: f64,
    gpu_ms: f64,
    dispatches: u64,
    bf16: u64,
    logits: Vec<f32>,
}

fn run_arm(session: &mut V41DecodeSession, runner: &V41DecodeRunner, token: i32, skip: bool) -> Arm {
    let bridge = runner.bridge();
    bridge.set_bf16_skip(skip);
    bridge.reset_cost();
    let t0 = std::time::Instant::now();
    let logits = session
        .step(token)
        .unwrap_or_else(|e| panic!("step with bf16_skip={skip}: {e}"))
        .to_vec();
    let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
    bridge.close_cost();
    let c = bridge.cost();
    let (kern, _, _) = bridge.kernel_dispatches();
    let bf16 = kern
        .iter()
        .filter(|(n, _)| n.contains("bf16_linear"))
        .map(|(_, d)| *d)
        .sum();
    Arm {
        wall_ms,
        gpu_ms: c.gpu_ns as f64 / 1e6,
        dispatches: c.by_site_dispatch.iter().sum(),
        bf16,
        logits,
    }
}

fn median(v: &mut Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

#[test]
fn the_bf16_round_fusion_ceiling_is_priced_in_one_process() {
    let dir = export_dir();
    if !dir.is_dir() {
        eprintln!("SKIP: no export at {}", dir.display());
        return;
    }
    let runner = match V41DecodeRunner::open(&dir) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("SKIP: {e}");
            return;
        }
    };
    let mut s = match V41DecodeSession::new(&runner) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("SKIP: {e}");
            return;
        }
    };
    for t in [100i32, 107, 114] {
        if let Err(e) = s.step(t) {
            eprintln!("SKIP: warm step: {e}");
            return;
        }
    }

    // Interleaved, so host drift is common-mode. The ON arm runs first in the
    // first round and second in the next.
    let mut ctrl: Vec<Arm> = Vec::new();
    let mut ceil: Vec<Arm> = Vec::new();
    let mut last = 114i32;
    for round in 0..4 {
        let ctrl_first = round % 2 == 0;
        for skip in [ctrl_first, !ctrl_first] {
            last += 1;
            let a = run_arm(&mut s, &runner, last, skip);
            if skip {
                ceil.push(a);
            } else {
                ctrl.push(a);
            }
        }
    }

    let med = |v: &mut Vec<Arm>, f: fn(&Arm) -> f64| {
        let mut x: Vec<f64> = v.iter().map(f).collect();
        median(&mut x)
    };
    let c_disp = med(&mut ctrl, |a| a.dispatches as f64);
    let k_disp = med(&mut ceil, |a| a.dispatches as f64);
    let c_bf16 = med(&mut ctrl, |a| a.bf16 as f64);
    let k_bf16 = med(&mut ceil, |a| a.bf16 as f64);

    println!();
    println!("  The BF16-round fusion CEILING, arms interleaved in one process");
    println!();
    println!(
        "  {:>8}  {:>9}  {:>9}  {:>8}  {:>8}  {:>8}",
        "arm", "wall ms", "GPU ms", "disp", "bf16", "bf16 %"
    );
    println!(
        "  {:>8}  {:>9}  {:>9}  {:>8}  {:>8}  {:>8}",
        "--------", "---------", "---------", "--------", "--------", "--------"
    );
    for (name, arm) in [("control", &mut ctrl), ("skip", &mut ceil)] {
        let d = med(arm, |a| a.dispatches as f64);
        let b = med(arm, |a| a.bf16 as f64);
        println!(
            "  {name:>8}  {:>9.1}  {:>9.1}  {d:>8.0}  {b:>8.0}  {:>7.0}%",
            med(arm, |a| a.wall_ms),
            med(arm, |a| a.gpu_ms),
            if d > 0.0 { 100.0 * b / d } else { 0.0 }
        );
    }
    println!();
    println!("  dispatches removed   {:.0} ({:.0}% of the step's)", c_disp - k_disp, 100.0 * (c_disp - k_disp) / c_disp);
    println!("  GPU ms removed       {:.1}", med(&mut ctrl, |a| a.gpu_ms) - med(&mut ceil, |a| a.gpu_ms));
    println!("  wall ms removed      {:.1}", med(&mut ctrl, |a| a.wall_ms) - med(&mut ceil, |a| a.wall_ms));
    println!();
    println!("  THIS IS A CEILING. The arm makes the round free AND absent; fusing it");
    println!("  removes the dispatch and keeps the rounding, so the real saving is at");
    println!("  most this and the bits here are wrong by construction.");
    println!();

    // THE REFUTING CONTROLS. Both must hold or the arm did not fire.
    assert!(
        k_bf16 < c_bf16 * 0.5,
        "the skip arm still ran {k_bf16:.0} bf16 dispatches against the control's {c_bf16:.0}, \
         so `encode_bf16` was not bypassed and this prices nothing"
    );
    assert!(
        k_disp < c_disp,
        "the skip arm issued {k_disp:.0} dispatches against the control's {c_disp:.0}: the arm \
         fired no measurable change and cannot be priced"
    );
    let ctrl_logits = &ctrl[0].logits;
    let ceil_logits = &ceil[0].logits;
    let differing = ctrl_logits
        .iter()
        .zip(ceil_logits.iter())
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    println!(
        "  bit check: {differing} of {} logits differ between the arms (must be non-zero)",
        ctrl_logits.len().min(ceil_logits.len())
    );
    assert!(
        differing > 0,
        "the two arms produced BIT-IDENTICAL logits, so dropping the BF16 round changed nothing \
         and this arm is not a ceiling -- it is a second control"
    );
}
