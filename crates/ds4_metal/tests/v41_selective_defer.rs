//! Selective wait-deferral: does not blocking where nothing is read buy the time?
//!
//! Row 151 sized this at 306 command buffers, 80 of which carry a host readback,
//! so 226 waits -- about 65 ms of blocking at 0.29 ms a wait -- are not required
//! by anything the host goes on to read. This builds that and measures it.
//!
//! WHAT MAKES IT CORRECT WHERE `DS4_V41_NO_WAIT` IS NOT. `no_wait` defers every
//! wait and never waits before a read, so the read copies an unwritten buffer
//! and the walk aborts (row 141: `expert 1053201004 is outside 0..192`). Here the
//! three readers call `wait_deferred` first, so every copy happens after the work
//! that fills it. Metal executes command buffers on one queue in commit order, so
//! deferring a wait reorders nothing.
//!
//! THE GATE IS BIT-IDENTITY, and unlike the ceiling arms of rows 141 and 149 this
//! arm is expected to PASS it: it changes when the host blocks, not what is
//! computed. If any reader is unhooked the bits move, and that is the only
//! failure mode worth catching -- a faster arm that computes something else is
//! not a result.
//!
//! THE ARMS ARE INTERLEAVED in one process, because this host's step time moves
//! by up to 4x across runs and an A-then-B comparison measures the machine.
//!
//! Run: DS4_V41_EXPERT_CACHE=48 cargo test --release -p ds4_metal \
//!        --test v41_selective_defer -- --nocapture --test-threads=1

use ds4_metal::v41_runner::{V41DecodeRunner, V41DecodeSession};
use std::path::PathBuf;

fn export_dir() -> PathBuf {
    std::env::var("DS4_V41_IQ1S_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("/Volumes/Data/coder/IQ2_XXS"))
}

struct M {
    wall_ms: f64,
    gpu_ms: f64,
    drain_ms: f64,
    encode_ms: f64,
    cbs: u64,
    readbacks: u64,
    logits: Vec<f32>,
}

fn step(s: &mut V41DecodeSession, r: &V41DecodeRunner, token: i32, defer: bool) -> M {
    step_sites(s, r, token, defer, &[])
}

fn step_sites(
    s: &mut V41DecodeSession,
    r: &V41DecodeRunner,
    token: i32,
    defer: bool,
    sites: &[&str],
) -> M {
    let bridge = r.bridge();
    bridge.set_defer_sites(sites);
    bridge.set_defer_waits(defer);
    bridge.reset_cost();
    let t0 = std::time::Instant::now();
    let logits = s
        .step(token)
        .unwrap_or_else(|e| panic!("step defer={defer}: {e}"))
        .to_vec();
    let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
    bridge.close_cost();
    let c = bridge.cost();
    M {
        wall_ms,
        gpu_ms: c.gpu_ns as f64 / 1e6,
        drain_ms: c.drain_ns as f64 / 1e6,
        encode_ms: c.encode_ns as f64 / 1e6,
        cbs: c.command_buffers,
        readbacks: c.readbacks,
        logits,
    }
}

fn median(v: &mut Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

#[test]
fn selective_deferral_is_bit_identical_and_priced() {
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

    let mut ctrl: Vec<M> = Vec::new();
    let mut defer: Vec<M> = Vec::new();
    let mut last = 114i32;
    for round in 0..4 {
        let ctrl_first = round % 2 == 0;
        for armed in [ctrl_first, !ctrl_first] {
            last += 1;
            let m = step(&mut s, &runner, last, armed);
            if armed {
                defer.push(m);
            } else {
                ctrl.push(m);
            }
        }
    }

    let med = |v: &mut Vec<M>, f: fn(&M) -> f64| {
        let mut x: Vec<f64> = v.iter().map(f).collect();
        median(&mut x)
    };

    println!();
    println!("  SELECTIVE WAIT-DEFERRAL, arms interleaved in one process");
    println!();
    println!(
        "  {:>8}  {:>9}  {:>9}  {:>9}  {:>9}  {:>6}  {:>5}",
        "arm", "wall ms", "GPU ms", "encode", "drain", "cbs", "reads"
    );
    println!(
        "  {:>8}  {:>9}  {:>9}  {:>9}  {:>9}  {:>6}  {:>5}",
        "--------", "---------", "---------", "---------", "---------", "------", "-----"
    );
    for (name, arm) in [("control", &mut ctrl), ("defer", &mut defer)] {
        println!(
            "  {name:>8}  {:>9.1}  {:>9.1}  {:>9.1}  {:>9.1}  {:>6.0}  {:>5.0}",
            med(arm, |m| m.wall_ms),
            med(arm, |m| m.gpu_ms),
            med(arm, |m| m.encode_ms),
            med(arm, |m| m.drain_ms),
            med(arm, |m| m.cbs as f64),
            med(arm, |m| m.readbacks as f64)
        );
    }
    println!();

    // THE GATE. Every bit, every token, both arms.
    let mut worst = 0usize;
    for k in 0..ctrl.len().min(defer.len()) {
        let d = ctrl[k]
            .logits
            .iter()
            .zip(defer[k].logits.iter())
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        worst = worst.max(d);
    }
    println!(
        "  bit check: worst {worst} of {} logits differ between the arms (must be 0)",
        ctrl[0].logits.len()
    );
    println!("  control drain {:.1} ms -> defer drain {:.1} ms", med(&mut ctrl, |m| m.drain_ms),
             med(&mut defer, |m| m.drain_ms));
    println!();
    println!("  drain is expected to FALL: on this arm the host does not sit through those");
    println!("  waits, so there is nothing to charge. A step that reported the same drain");
    println!("  while deferring would mean the deferral did not happen.");
    println!();

    assert_eq!(
        worst, 0,
        "the deferred arm produced {worst} differing logits: a reader is not calling \
         `wait_deferred` before copying, or a deferred buffer is reused before it completes. \
         This arm must be bit-identical -- it changes WHEN the host blocks, not what is computed"
    );
    let d_ctrl = med(&mut ctrl, |m| m.drain_ms);
    let d_def = med(&mut defer, |m| m.drain_ms);
    assert!(
        d_def < d_ctrl,
        "drain did not fall ({d_ctrl:.1} -> {d_def:.1} ms), so no wait was actually deferred and \
         the arm did not fire"
    );
}

/// Which site breaks bit-identity? Deferral is turned on for one site at a time,
/// so the answer is a list rather than a bisection by hand.
#[test]
fn find_which_sites_survive_deferral() {
    let dir = export_dir();
    if !dir.is_dir() {
        eprintln!("SKIP: no export at {}", dir.display());
        return;
    }
    let Ok(runner) = V41DecodeRunner::open(&dir) else {
        eprintln!("SKIP: no bridge");
        return;
    };
    let Ok(mut s0) = V41DecodeSession::new(&runner) else {
        eprintln!("SKIP: no session");
        return;
    };
    let Ok(mut s1) = V41DecodeSession::new(&runner) else {
        eprintln!("SKIP: no second session");
        return;
    };
    for t in [100i32, 107, 114] {
        let _ = s0.step(t);
        let _ = s1.step(t);
    }

    // The sites that carry weight bytes or many dispatches.
    let sites = [
        "attn_project", "attn_out_chain", "attention", "hc_mix_norm", "routed_moe",
        "router", "matvec_f32", "matvec_q5_K", "indexer_score", "compressor",
        "engram_pool", "indexer_topk", "hc_sum_norm",
    ];
    // NULL ARM FIRST. If two sessions fed the same tokens disagree with NO
    // deferral on either side, the harness is comparing two different models and
    // every number below is noise. The first version of this test had no null
    // arm and reported "129,280 differ" for every site, including one-site arms,
    // which is a broken control rather than a broken engine.
    let n0 = step_sites(&mut s0, &runner, 115, false, &[]);
    let n1 = step_sites(&mut s1, &runner, 115, false, &[]);
    let nd = n0.logits.iter().zip(n1.logits.iter())
        .filter(|(x, y)| x.to_bits() != y.to_bits()).count();
    println!();
    println!("  null arm (both sides waiting): {nd} of {} differ", n0.logits.len());
    assert_eq!(
        nd, 0,
        "two sessions fed the same token disagree with NO deferral on either side, so this \
         harness cannot attribute a difference to deferral"
    );
    println!();
    println!("  per-site deferral, one arm at a time (must be bit-identical):");
    for site in sites {
        // Both sessions are driven two positions forward so they stay in step.
        let tok = 116 + (site.len() as i32 % 7);
        let a = step_sites(&mut s0, &runner, tok, false, &[site]);
        let b = step_sites(&mut s1, &runner, tok, true, &[site]);
        let d = a
            .logits
            .iter()
            .zip(b.logits.iter())
            .filter(|(x, y)| x.to_bits() != y.to_bits())
            .count();
        let am = |v: &[f32]| v.iter().enumerate().max_by(|x, y| x.1.partial_cmp(y.1).unwrap()).map(|(i, _)| i).unwrap_or(0);
        let finite = |v: &[f32]| v.iter().filter(|x| x.is_finite()).count();
        println!(
            "    {site:<16} diff {d:>7}  drain {:.1} -> {:.1} ms  argmax {} vs {}  finite {}/{}",
            a.drain_ms, b.drain_ms, am(&a.logits), am(&b.logits),
            finite(&a.logits), finite(&b.logits)
        );
    }
    println!();
}
