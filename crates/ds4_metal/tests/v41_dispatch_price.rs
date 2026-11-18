//! What does ONE dispatch cost, per kernel?
//!
//! Row 157 showed row 143's `11.8 us + 3.37 us/MB` intercept is a cross-sectional
//! average rather than a price: the measured spread between the BF16 population
//! (4.17 us) and the step's average (31.05 us) is 7.4x. This prices individual
//! kernels to get the table that replaces the intercept.
//!
//! `DS4_V41_DOUBLE_KERNEL` re-issues every dispatch of a named kernel a second
//! time, into the same output, so the work doubles and the answer cannot change.
//! The marginal cost is (dGPU / dExtraDispatches) with both arms interleaved.
//!
//! TWO DEFECTS HAD TO BE FIXED BEFORE THIS MEASURED ANYTHING, and both are worth
//! keeping in view because each produced a confident zero:
//!
//! 1. `reset_cost` called `set_double_pattern(env)` unconditionally at every token
//!    boundary, so a runtime arm was wiped before the step encoded a single
//!    dispatch. Fixed with the `double_forced` latch -- the third field to need
//!    that pattern, after `no_wait` and `bf16_skip`.
//! 2. The first version compared the two arms' logits, which are for DIFFERENT
//!    tokens because interleaving advances the session. That column read
//!    "129,280 differ" for every kernel and meant nothing. It is gone. The
//!    non-vacuity check is now `double_bound()` -- does the pattern name a
//!    registered pipeline -- plus a positive dispatch delta, which is the
//!    question that column was wrongly standing in for.
//!
//! Run: DS4_V41_EXPERT_CACHE=48 cargo test --release -p ds4_metal \
//!        --test v41_dispatch_price -- --nocapture --test-threads=1

use ds4_metal::v41_runner::{V41DecodeRunner, V41DecodeSession};
use std::path::PathBuf;

fn export_dir() -> PathBuf {
    std::env::var("DS4_V41_IQ1S_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("/Volumes/Data/coder/IQ2_XXS"))
}

struct M {
    gpu_ms: f64,
    disp: u64,
    wall_ms: f64,
    bound: bool,
}

fn step(s: &mut V41DecodeSession, r: &V41DecodeRunner, token: i32, pattern: Option<&str>) -> M {
    let bridge = r.bridge();
    bridge.set_double_pattern(pattern.map(|p| p.to_string()));
    bridge.reset_cost();
    let t0 = std::time::Instant::now();
    s.step(token)
        .unwrap_or_else(|e| panic!("step pattern={pattern:?}: {e}"));
    let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
    bridge.close_cost();
    let c = bridge.cost();
    M {
        gpu_ms: c.gpu_ns as f64 / 1e6,
        disp: c.by_site_dispatch.iter().sum(),
        wall_ms,
        bound: bridge.double_bound(),
    }
}

#[test]
fn the_per_dispatch_price_is_a_function_of_the_kernel() {
    let dir = export_dir();
    if !dir.is_dir() {
        eprintln!("SKIP: no export at {}", dir.display());
        return;
    }
    let Ok(runner) = V41DecodeRunner::open(&dir) else {
        eprintln!("SKIP: no bridge");
        return;
    };
    let Ok(mut s) = V41DecodeSession::new(&runner) else {
        eprintln!("SKIP: no session");
        return;
    };
    for t in [100i32, 107, 114] {
        if let Err(e) = s.step(t) {
            eprintln!("SKIP: warm step: {e}");
            return;
        }
    }

    let kernels = ["bf16_linear", "laguna_q5_K_matvec_fast", "hc_expand4", "add2_f32"];

    println!();
    println!("  marginal cost of one dispatch, by kernel (doubling arm, interleaved)");
    println!();
    println!("  {:>26}  {:>9}  {:>8}  {:>9}  {:>7}", "kernel", "extra d.", "dGPU ms", "us/disp", "bound");
    println!("  {:>26}  {:>9}  {:>8}  {:>9}  {:>7}", "--------------------------", "---------", "--------", "---------", "-------");

    let mut last = 114i32;
    let mut control_gpu: Vec<f64> = Vec::new();
    let mut control_disp: Vec<f64> = Vec::new();
    let mut prices: Vec<(String, f64)> = Vec::new();
    let mut unbound: Vec<&str> = Vec::new();

    for k in kernels {
        last += 1;
        let c = step(&mut s, &runner, last, None);
        last += 1;
        let d = step(&mut s, &runner, last, Some(k));
        control_gpu.push(c.gpu_ms);
        control_disp.push(c.disp as f64);

        let dg = d.disp as f64 - c.disp as f64;
        let dgpu = d.gpu_ms - c.gpu_ms;
        // A price needs a population. `add2_f32` runs 40 times a step, so
        // doubling it adds 40 dispatches and the GPU delta is inside the noise:
        // the first run priced it at MINUS 58 us a dispatch. Below MIN_POP the
        // row is printed but not quoted, because a negative marginal cost is not
        // a cheap kernel, it is a division by a sample too small to mean
        // anything.
        const MIN_POP: f64 = 40.0;
        let price = if dg >= MIN_POP { dgpu * 1000.0 / dg } else { f64::NAN };
        println!(
            "  {k:>26}  {dg:>9.0}  {dgpu:>8.1}  {price:>9.2}  {:>7}",
            if d.bound { "yes" } else { "NO" }
        );
        if !d.bound {
            unbound.push(k);
        } else if price.is_finite() {
            prices.push((k.to_string(), price));
        }
    }

    let cg = median(&mut control_gpu.clone());
    let cd = median(&mut control_disp.clone());
    let avg = cg * 1000.0 / cd;
    println!("  (prices need >= 40 extra dispatches; smaller populations print NaN)");
    println!();
    println!("  control: GPU {cg:.1} ms over {cd:.0} dispatches = {avg:.2} us a dispatch on average");
    println!("  row 157's two reference points: BF16 4.17 us, average 31.05 us");
    println!();
    for (k, p) in prices.iter() {
        println!("  {k:<26} {p:>7.2} us a dispatch, {:.1}x the average", p / avg);
    }
    println!();

    // NON-VACUITY, and it is the check the first version got wrong: an arm that
    // does not bind prices nothing, and reports a delta of ~0 that looks exactly
    // like a genuine null result.
    assert!(
        unbound.is_empty(),
        "these kernels did not bind at all: {unbound:?} -- the pattern reached no registered \
         pipeline name, so their rows are control measured against control"
    );
    // A kernel below MIN_POP is expected to be excluded, so the count is not
    // required to be all of them -- but at least the big populations must have
    // priced, or the arm bound and did nothing.
    assert!(
        prices.len() >= 3,
        "only {} of {} bound kernels produced a price above the population floor; the big \
         populations (509, 209, 47 extra dispatches) must price",
        prices.len(),
        kernels.len()
    );
}

fn median(v: &mut Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}
