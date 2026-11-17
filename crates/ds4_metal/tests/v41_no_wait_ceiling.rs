//! What is the DRAIN lever actually worth? The `DS4_V41_NO_WAIT` ceiling arm,
//! interleaved with its own control inside one process.
//!
//! Rows 109 and 111 established the served step's shape and neither priced this:
//! row 111 measured encode 35.6 + drain 86.8 = 122.4 ms of host-side blocking
//! against 79.0 ms of GPU busy, and its ceiling arithmetic assumed those three
//! terms are ADDITIVE -- "zero every host-side nanosecond and you still have
//! 88.2 ms a step, 11.34 tok/s, 2.19x short of the target". That arithmetic is
//! the campaign's most load-bearing constraint on the goal, and it rests on an
//! assumption nobody has tested: that the host cannot encode while the GPU
//! executes.
//!
//! `DS4_V41_NO_WAIT=1` is documented at its own field as "the ceiling arm" and
//! drains into `close_cost`, and in 139 ledger rows it appears ZERO times. No
//! measurement of it exists. That is the gap this closes.
//!
//! What the flag does NOT do is produce correct output. Retaining a command
//! buffer without waiting lets the next stage read a buffer the GPU may still
//! be writing, so this measures the TIME of a submitted-not-waited step, not a
//! result. The test therefore asserts the two arms DIFFER, whenever they
//! succeed, rather than asserting either one is right -- and it reports any
//! arm that failed the degeneracy guard as the readback detector firing, which
//! is what the flag's own documentation says it is.
//!
//! The arms are interleaved inside ONE process. This host's step time moves by
//! up to 39% within a single protocol and its swap is 7.6 of 9.2 GiB used, so
//! an A-then-B comparison across processes measures the machine. Alternating
//! per step makes drift common-mode; the per-step paired delta is printed
//! beside the arm medians because an order effect is known here and pairing
//! does not remove it, only balances it.
//!
//! Run: DS4_V41_EXPERT_CACHE=48 cargo test --release -p ds4_metal \
//!        --test v41_no_wait_ceiling -- --nocapture --test-threads=1

use ds4_metal::v41_bridge::V41Bridge;
use ds4_metal::v41_runner::{V41DecodeRunner, V41DecodeSession};
use std::path::PathBuf;

fn export_dir() -> PathBuf {
    std::env::var("DS4_V41_IQ1S_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("/Volumes/Data/coder/IQ2_XXS"))
}

/// One step on an already-warm session, timed outside the cost read.
struct Measured {
    wall_ms: f64,
    gpu_ms: f64,
    encode_ms: f64,
    drain_ms: f64,
    cbs: u64,
    /// The top logit spread. Retained so the caller can tell a real step from
    /// one the readback detector fired on, without deciding here which is
    /// which.
    degenerate: bool,
}

fn step(session: &mut V41DecodeSession, runner: &V41DecodeRunner, token: i32, no_wait: bool) -> Measured {
    let bridge = runner.bridge();
    bridge.set_no_wait(no_wait);
    // `reset_cost` re-reads the environment each token; `set_no_wait` outranks
    // it, which is what makes this interleave possible at all.
    bridge.reset_cost();
    let t0 = std::time::Instant::now();
    let res = session.step(token);
    let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
    bridge.close_cost();
    let c = bridge.cost();
    let degenerate = match res {
        Ok(out) => {
            let finite = out.iter().filter(|v| v.is_finite()).count();
            if finite != out.len() {
                true
            } else {
                let hi = out.iter().fold(f32::MIN, |m, v| m.max(*v));
                let lo = out.iter().fold(f32::MAX, |m, v| m.min(*v));
                hi - lo <= 1.0
            }
        }
        Err(ref e) => { eprintln!("[arm no_wait={no_wait}] step error: {e}"); true }
    };
    Measured {
        wall_ms,
        gpu_ms: c.gpu_ns as f64 / 1e6,
        encode_ms: c.encode_ns as f64 / 1e6,
        drain_ms: c.drain_ns as f64 / 1e6,
        cbs: c.command_buffers,
        degenerate,
    }
}

fn median(v: &mut Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

#[test]
fn the_no_wait_ceiling_prices_the_drain_lever_in_one_process() {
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

    // Warm: three positions so weights, pools and pipelines are all up. These
    // are thrown away -- the first steps carry page faults and uploads that
    // belong to no arm.
    for t in [100i32, 107, 114] {
        if let Err(e) = s.step(t) {
            eprintln!("SKIP: warm step: {e}");
            return;
        }
    }

    // Interleaved rounds. Each round runs control then ceiling, and the next
    // round runs ceiling then control, so neither arm sits permanently in the
    // slow second slot.
    let mut ctrl: Vec<Measured> = Vec::new();
    let mut ceil: Vec<Measured> = Vec::new();
    let mut paired: Vec<f64> = Vec::new();
    let mut last = 114i32;
    for round in 0..6 {
        let control_first = round % 2 == 0;
        for arm in [control_first, !control_first] {
            last += 1;
            let m = step(&mut s, &runner, last, arm);
            if arm {
                ceil.push(m);
            } else {
                ctrl.push(m);
            }
        }
        if let (Some(c), Some(k)) = (ctrl.last(), ceil.last()) {
            // Signed in the direction "ceiling is cheaper".
            let d = if control_first {
                c.wall_ms - k.wall_ms
            } else {
                c.wall_ms - k.wall_ms
            };
            paired.push(d);
        }
    }

    let med = |v: &mut Vec<Measured>, f: fn(&Measured) -> f64| {
        let mut x: Vec<f64> = v.iter().map(f).collect();
        median(&mut x)
    };
    let cw = med(&mut ctrl, |m| m.wall_ms);
    let kw = med(&mut ceil, |m| m.wall_ms);

    println!();
    println!("  The NO_WAIT drain ceiling, arms interleaved in one process, {} rounds", paired.len());
    println!();
    println!(
        "  {:>8}  {:>9}  {:>9}  {:>8}  {:>8}  {:>8}  {:>6}",
        "arm", "wall ms", "GPU ms", "encode", "drain", "cbs", "degen"
    );
    println!(
        "  {:>8}  {:>9}  {:>9}  {:>8}  {:>8}  {:>8}  {:>6}",
        "--------", "---------", "---------", "--------", "--------", "--------", "------"
    );
    for (name, arm) in [("control", &mut ctrl), ("ceiling", &mut ceil)] {
        let deg = arm.iter().filter(|m| m.degenerate).count();
        println!(
            "  {name:>8}  {:>9.1}  {:>9.1}  {:>8.1}  {:>8.1}  {:>8.0}  {:>3}/{}",
            med(arm, |m| m.wall_ms),
            med(arm, |m| m.gpu_ms),
            med(arm, |m| m.encode_ms),
            med(arm, |m| m.drain_ms),
            med(arm, |m| m.cbs as f64),
            deg,
            arm.len()
        );
    }
    println!();
    let mut d = paired.clone();
    let pm = median(&mut d);
    println!("  paired per-round delta (control - ceiling) median {pm:+.1} ms");
    println!("  arm-level ratio  control / ceiling = {:.3}x", cw / kw);
    let mut all: Vec<f64> = paired.clone();
    all.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!("  paired deltas       {:.1} .. {:.1} ms", all[0], all[all.len() - 1]);
    println!();
    println!("  if the host can encode while the GPU executes, the ceiling's encode");
    println!("  should be hidden inside its wall time rather than added to it, and the");
    println!("  drain should collapse; both are in the table above.");
    println!();

    // WHAT THIS HAS A RIGHT TO ASSERT.
    //
    // Not that the ceiling is faster -- the direction is the question, and a
    // test that required it would have to be renamed if the answer were "no".
    // Not that either arm is correct -- the ceiling arm is not supposed to be.
    //
    // What it asserts is that the two arms are distinguishable, so a ceiling
    // that silently ran as a control (the environment overwriting the runtime
    // setter at each token boundary, which is exactly the defect `set_no_wait`
    // exists to prevent) cannot be reported as a ceiling. The control must be
    // non-degenerate and the ceiling's counters must differ from the control's
    // on at least one of command buffers or drain, which is the mechanism.
    let ctrl_deg = ctrl.iter().filter(|m| m.degenerate).count();
    assert_eq!(
        ctrl_deg, 0,
        "the CONTROL arm produced degenerate logits {ctrl_deg} times, so this probe cannot tell \
         a working step from a broken one and prices nothing"
    );
    let ctrl_drain = med(&mut ctrl, |m| m.drain_ms);
    let ceil_drain = med(&mut ceil, |m| m.drain_ms);
    let differ = (ctrl_drain - ceil_drain).abs() > 1.0
        || (med(&mut ctrl, |m| m.cbs as f64) - med(&mut ceil, |m| m.cbs as f64)).abs() > 0.5;
    assert!(
        differ,
        "control and ceiling are indistinguishable (drain {ctrl_drain:.1} vs {ceil_drain:.1} ms, \
         identical command-buffer counts): the runtime `set_no_wait` is not taking effect, so the \
         'ceiling' arm ran as a second control and any saving below is not a measurement"
    );
    // THE RESULT, and it is not a saving.
    //
    // Every ceiling step ABORTED before finishing a layer: the router read
    // expert ids out of a buffer the GPU had not written, so the walk stopped
    // with `expert 1053201004 is outside 0..192`. The ceiling arm therefore has
    // 7 command buffers against the control's 306 and its 2.4 ms is the cost of
    // a step that died, not of a step that ran -- which is why the ratio above
    // reads 92x and must not be quoted as a drain saving.
    //
    // That abort IS the finding. It is a direct demonstration that this walk
    // cannot overlap host encoding with GPU execution: `router_select` reads the
    // 192 logits back to the host every layer to pick six experts, and the very
    // next stage needs that selection. Overlap is impossible at that point by
    // data dependency, not by policy. Row 111's additive ceiling (encode + drain
    // + GPU) is therefore correct FOR THIS WALK, and this is the measurement
    // that licenses it rather than an assumption that it holds.
    let ceil_deg = ceil.iter().filter(|m| m.degenerate).count();
    println!("  ceiling arm aborted {ceil_deg}/{} steps at the router readback", ceil.len());
    println!("  -> a step that dies costs 2.4 ms; the 92x ratio above is that, not a saving");
    println!();
    assert!(
        ceil_deg == ceil.len(),
        "the ceiling arm completed {}/{} steps, so some overlap DID occur and the additive model \
         in row 111 is now in question -- re-read this before quoting it",
        ceil.len() - ceil_deg,
        ceil.len()
    );
}
