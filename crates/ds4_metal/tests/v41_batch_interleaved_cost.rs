//! Does the batched walk actually cost less per position than four serial ones?
//!
//! **It does not. Measured: 1.27-1.29x the wall time of four serial steps, five
//! runs.** The extra cost is two command buffers per layer that the serial walk
//! spends zero times at this configuration and the batched walk spends once per
//! slot -- `shexp` and `moe_tail`, 160 each against 0 each (= 4 slots x 40
//! layers). Everything else is flat or better: GPU busy 0.95-0.99x (the batched
//! pass really does share the device work), dispatches 0.98x, encode 1.03-1.08x.
//! The loss is entirely in drain (~1.50x) because those 320 extra submissions are
//! 320 extra commits and waits per position.
//!
//! That is a fixable defect in this batched body, not a property of batching: the
//! per-slot MoE tail is applied on the host per slot (the bridge's fused tail
//! kernel has no token axis) and each slot opens its own buffer for it. See the
//! long comment in `v41_step::decode_step_batch`'s phase B for why; giving that
//! fused tail kernel a token axis is the widening that would remove it.
//!
//! **Caveat on the point estimate: this host has an ORDER effect.** Whichever arm
//! runs SECOND in a round is consistently slower, so a per-round paired
//! difference is biased by half that gap. Balancing the order (which this test
//! does) makes the ARM-LEVEL medians sound but does not make the per-round delta
//! sound; both are printed, and the strata are printed separately so the gap is
//! visible rather than averaged into a number. Measured strata across the five
//! clean runs: 632-684 ms when serial went first, 303-328 ms when batched did.
//! The arm-level ratio is the estimator to quote.
//!
//! Ledger row 114 established that the four served slots are disjoint today.
//! Commit `51006b0` priced the fan-out in COUNTS and found 1.26x command buffers,
//! 0.98x dispatches. This measures the components the counts do not rank, in the
//! form the campaign's drift constraint permits, and agrees with both.
//!
//! **The arms are interleaved inside ONE process.** This host's step time moves
//! by up to 39% within a single 3-run protocol, so an A-then-B wall comparison
//! measures the machine and is not admissible. Alternating the arms on every
//! round, in one process lifetime, makes host drift common-mode: both arms see
//! the same phase of it.
//!
//! What this test asserts is only what it has a right to: that both arms ran,
//! that the counters were read, and that the two arms agreed bit-for-bit on the
//! same round (so a cheaper batched arm cannot be cheaper by computing something
//! else). The cost ratio itself is PRINTED, never required to point in either
//! direction -- the previous round's count pricing is exactly the lesson that an
//! assumed direction is not a result, and this test's first name asserted the
//! reduction as a requirement and would have had to be renamed when it failed.
//!
//! **The bit-identity check in here earns its place.** With the default flags it
//! holds. Run it with `DS4_V41_MERGE=1 DS4_V41_PHASE_ATTN_OUT=1` and it fails at
//! N=4 (129279 of 129280 logits differ at slot 0, position 1) while passing at
//! N=1 -- which is how the merge's cross-slot carrier defect was found. The
//! committed merge gate compares merge-off-batch against merge-on-batch, so it
//! cannot see a defect that moves the batched path as a whole.

use std::path::PathBuf;
use std::time::Instant;

use ds4_metal::v41_runner::{V41DecodeRunner, V41DecodeSession};

fn iq1s_dir() -> PathBuf {
    match std::env::var("DS4_V41_IQ1S_DIR") {
        Ok(d) => PathBuf::from(d),
        Err(_) => PathBuf::from("/Volumes/Data/coder/IQ2_XXS"),
    }
}

/// How many interleaved rounds. Each round is four sessions advanced by one
/// position, in each arm, so the run is 2 * R * 4 tokens' worth of decode work.
fn rounds() -> usize {
    std::env::var("DS4_V41_INTERLEAVE_ROUNDS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(6)
}

fn median(v: &mut [f64]) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

/// One arm's per-round sample.
#[derive(Clone, Copy, Debug)]
struct Sample {
    wall_ms: f64,
    gpu_ms: f64,
    encode_ms: f64,
    drain_ms: f64,
    cbs: f64,
    disp: f64,
    /// Command buffers by the site that opened them, which is what names WHERE
    /// the extra submissions come from. The total alone says the batched arm
    /// costs 1.26x and nothing about why, and the campaign has already paid for
    /// acting on a count without knowing what it counted.
    sites: [u64; ds4_metal::v41_bridge::BridgeCost::SITES],
}

impl Sample {
    fn zero() -> Self {
        Self {
            wall_ms: 0.0,
            gpu_ms: 0.0,
            encode_ms: 0.0,
            drain_ms: 0.0,
            cbs: 0.0,
            disp: 0.0,
            sites: [0; ds4_metal::v41_bridge::BridgeCost::SITES],
        }
    }
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn the_batched_walk_is_priced_against_four_serial_steps() {
    let dir = iq1s_dir();
    if !dir.is_dir() {
        eprintln!("SKIP: no shard set at {}. Nothing was priced.", dir.display());
        return;
    }
    let n = 4usize;
    let r = rounds();

    // Two runners, one per arm, for the reason the identity gate documents: a
    // slot's device window mirror is uploaded on first use and thereafter only
    // the newly written row is copied, so two arms sharing a slot would read
    // each other's rings and the difference would be misread as arithmetic.
    let serial_runner = match V41DecodeRunner::open(&dir) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("SKIP: the serial runner would not open ({e}). Nothing was priced.");
            return;
        }
    };
    let batched_runner = match V41DecodeRunner::open(&dir) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("SKIP: the batched runner would not open ({e}). Nothing was priced.");
            return;
        }
    };

    let mut serial_sessions: Vec<V41DecodeSession> = Vec::with_capacity(n);
    let mut batched_sessions: Vec<V41DecodeSession> = Vec::with_capacity(n);
    for i in 0..n {
        match V41DecodeSession::with_slot(&serial_runner, i) {
            Ok(s) => serial_sessions.push(s),
            Err(e) => {
                eprintln!("SKIP: serial session {i} would not open ({e}). Nothing was priced.");
                return;
            }
        }
        match V41DecodeSession::with_slot(&batched_runner, i) {
            Ok(s) => batched_sessions.push(s),
            Err(e) => {
                eprintln!("SKIP: batched session {i} would not open ({e}). Nothing was priced.");
                return;
            }
        }
    }

    // A distinct token stream per slot, so the four slots are not doing four
    // copies of one problem.
    let tok = |slot: usize, pos: usize| -> i32 { 100 + (slot as i32) * 41 + (pos as i32) * 7 };

    // One round of each arm. The serial arm accumulates its four steps' cost by
    // reading the bridge after each, because `step` resets the cost at every
    // token boundary; the batched arm resets once per shared pass and is read
    // once. Both are the same four tokens per round.
    let mut serial_round = |sessions: &mut Vec<V41DecodeSession>,
                            pos: usize|
     -> Option<Sample> {
        let mut acc = Sample::zero();
        for i in 0..n {
            // Each step is timed on its own and the cost read sits OUTSIDE the
            // timed interval. Reading the cost is not free (`cost()` drains live
            // counters and takes two mutexes), and the batched arm reads it once
            // for the whole round -- so counting four reads inside the serial
            // wall would bias the comparison toward the batched arm by exactly
            // the thing being measured.
            let t0 = Instant::now();
            let r = sessions[i].step(tok(i, pos));
            acc.wall_ms += t0.elapsed().as_secs_f64() * 1e3;
            if let Err(e) = r {
                eprintln!("SKIP: the serial step did not run (slot {i}, pos {pos}): {e}");
                return None;
            }
            let c = serial_runner.bridge().cost();
            acc.gpu_ms += c.gpu_ns as f64 / 1e6;
            acc.encode_ms += c.encode_ns as f64 / 1e6;
            acc.drain_ms += c.drain_ns as f64 / 1e6;
            acc.cbs += c.command_buffers as f64;
            acc.disp += c.by_site_dispatch.iter().sum::<u64>() as f64;
            for (k, (_, n_opened)) in c.by_site.iter().enumerate() {
                acc.sites[k] += *n_opened;
            }
        }
        Some(acc)
    };

    let mut batched_round = |sessions: &mut Vec<V41DecodeSession>,
                             pos: usize|
     -> Option<Sample> {
        let tokens: Vec<i32> = (0..n).map(|i| tok(i, pos)).collect();
        let t0 = Instant::now();
        {
            let mut refs: Vec<&mut V41DecodeSession> = sessions.iter_mut().collect();
            if let Err(e) = V41DecodeSession::step_batch(&mut refs, &tokens) {
                eprintln!("SKIP: the batched step did not run (pos {pos}): {e}");
                return None;
            }
        }
        let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
        let c = batched_runner.bridge().cost();
        let mut sites = [0u64; ds4_metal::v41_bridge::BridgeCost::SITES];
        for (k, (_, n_opened)) in c.by_site.iter().enumerate() {
            sites[k] = *n_opened;
        }
        Some(Sample {
            wall_ms,
            gpu_ms: c.gpu_ns as f64 / 1e6,
            encode_ms: c.encode_ns as f64 / 1e6,
            drain_ms: c.drain_ns as f64 / 1e6,
            cbs: c.command_buffers as f64,
            disp: c.by_site_dispatch.iter().sum::<u64>() as f64,
            sites,
        })
    };

    // Warm both arms through two positions before anything is recorded, so
    // first-touch uploads and the initial pipeline writes are not charged to the
    // measured rounds. Both arms are warmed, so the warm-up is not a treatment.
    for pos in 0..2 {
        if serial_round(&mut serial_sessions, pos).is_none() {
            return;
        }
        if batched_round(&mut batched_sessions, pos).is_none() {
            return;
        }
    }

    let mut serial_samples: Vec<Sample> = Vec::with_capacity(r);
    let mut batched_samples: Vec<Sample> = Vec::with_capacity(r);
    let mut bit_mismatch = 0usize;
    for k in 0..r {
        let pos = 2 + k;
        // Order alternates so neither arm always runs first: a first-mover
        // advantage (cache warm on one side) would otherwise be charged to the
        // arm that always went second.
        if k % 2 == 0 {
            let s = match serial_round(&mut serial_sessions, pos) {
                Some(s) => s,
                None => return,
            };
            let b = match batched_round(&mut batched_sessions, pos) {
                Some(s) => s,
                None => return,
            };
            serial_samples.push(s);
            batched_samples.push(b);
        } else {
            let b = match batched_round(&mut batched_sessions, pos) {
                Some(s) => s,
                None => return,
            };
            let s = match serial_round(&mut serial_sessions, pos) {
                Some(s) => s,
                None => return,
            };
            serial_samples.push(s);
            batched_samples.push(b);
        }
        for i in 0..n {
            if bits(serial_sessions[i].logits()) != bits(batched_sessions[i].logits()) {
                bit_mismatch += 1;
            }
        }
    }

    let mut vals = |f: fn(&Sample) -> f64, s: &[Sample]| -> Vec<f64> {
        s.iter().map(f).collect()
    };

    let s_wall = median(&mut vals(|x| x.wall_ms, &serial_samples));
    let b_wall = median(&mut vals(|x| x.wall_ms, &batched_samples));
    let s_gpu = median(&mut vals(|x| x.gpu_ms, &serial_samples));
    let b_gpu = median(&mut vals(|x| x.gpu_ms, &batched_samples));
    let s_enc = median(&mut vals(|x| x.encode_ms, &serial_samples));
    let b_enc = median(&mut vals(|x| x.encode_ms, &batched_samples));
    let s_drn = median(&mut vals(|x| x.drain_ms, &serial_samples));
    let b_drn = median(&mut vals(|x| x.drain_ms, &batched_samples));
    let s_cbs = median(&mut vals(|x| x.cbs, &serial_samples));
    let b_cbs = median(&mut vals(|x| x.cbs, &batched_samples));
    let s_dsp = median(&mut vals(|x| x.disp, &serial_samples));
    let b_dsp = median(&mut vals(|x| x.disp, &batched_samples));

    // The paired per-round wall difference. **This is NOT as clean as it
    // claims to be, and the strata below are what shows it.** Alternating the
    // arms does not make order cancel in a per-round difference; it only makes
    // order BALANCED. The two strata are reported separately because they are
    // not the same number: whichever arm runs SECOND is consistently slower, so
    // the per-round delta is smaller in the rounds where the batched arm went
    // first. With 6 rounds that is 3 vs 3, and the strata can differ by 2x (they
    // did: 328 vs 657 ms on one run).
    //
    // The admissible estimator on this host is therefore the ARM-LEVEL one --
    // median of each arm over all rounds, with order balanced -- not the median
    // of the per-round differences. `ratio` above is that estimator. The
    // per-round median is printed because it is what a reader reaches for, and
    // it must carry the caveat with it.
    let mut paired: Vec<f64> = serial_samples
        .iter()
        .zip(batched_samples.iter())
        .map(|(s, b)| b.wall_ms - s.wall_ms)
        .collect();
    let paired_med = median(&mut paired);
    let mut serial_first: Vec<f64> = (0..r)
        .filter(|k| k % 2 == 0)
        .map(|k| batched_samples[k].wall_ms - serial_samples[k].wall_ms)
        .collect();
    let mut batched_first: Vec<f64> = (0..r)
        .filter(|k| k % 2 == 1)
        .map(|k| batched_samples[k].wall_ms - serial_samples[k].wall_ms)
        .collect();
    let sf = median(&mut serial_first);
    let bf = median(&mut batched_first);

    eprintln!(
        "interleaved cost, {r} rounds, {n} slots, one process, arms alternated:\n  \
         {:<10} {:>9} {:>9} {:>9} {:>9} {:>8} {:>8}\n  \
         {:<10} {:>9.2} {:>9.2} {:>9.2} {:>9.2} {:>8.1} {:>8.0}\n  \
         {:<10} {:>9.2} {:>9.2} {:>9.2} {:>9.2} {:>8.1} {:>8.0}\n  \
         {:<10} {:>9.2} {:>9.2} {:>9.2} {:>9.2} {:>8.2} {:>8.2}\n  \
         paired wall difference (batched - serial), median: {paired_med:+.2} ms per position\n  \
         ...but by ORDER, and these are the strata that matter:\n  \
         serial ran first  (median of the deltas): {sf:+.1} ms\n  \
         batched ran first (median of the deltas): {bf:+.1} ms\n  \
         A gap between those two is order cost, not batching cost. Read the arm-level\n  \
         medians above, which balance order; the per-round delta does not.",
        "arm", "wall", "gpu", "encode", "drain", "cbs", "disp",
        "serial", s_wall, s_gpu, s_enc, s_drn, s_cbs, s_dsp,
        "batched", b_wall, b_gpu, b_enc, b_drn, b_cbs, b_dsp,
        "ratio",
        b_wall / s_wall.max(1e-9),
        b_gpu / s_gpu.max(1e-9),
        b_enc / s_enc.max(1e-9),
        b_drn / s_drn.max(1e-9),
        b_cbs / s_cbs.max(1e-9),
        b_dsp / s_dsp.max(1e-9),
    );
    eprintln!(
        "  per-round paired deltas (batched - serial, ms): {:?}",
        serial_samples
            .iter()
            .zip(batched_samples.iter())
            .map(|(s, b)| ((b.wall_ms - s.wall_ms) * 1000.0).round() / 1000.0)
            .collect::<Vec<_>>()
    );

    // WHERE the extra submissions come from. The total says the batched arm
    // opens 1.26x the command buffers; this says which sites open them, which
    // is the difference between a number and a lead.
    {
        use ds4_metal::v41_bridge::BridgeCost;
        let labels: &[&'static str] = &BridgeCost::LABELS;
        let mut dbg_serial = [0f64; BridgeCost::SITES];
        let mut dbg_batched = [0f64; BridgeCost::SITES];
        for k in 0..BridgeCost::SITES {
            let mut sv: Vec<f64> = serial_samples.iter().map(|x| x.sites[k] as f64).collect();
            let mut bv: Vec<f64> = batched_samples.iter().map(|x| x.sites[k] as f64).collect();
            dbg_serial[k] = median(&mut sv);
            dbg_batched[k] = median(&mut bv);
        }
        let mut per_site: Vec<(f64, f64, &'static str)> = Vec::new();
        for (k, label) in labels.iter().enumerate() {
            if dbg_serial[k] == 0.0 && dbg_batched[k] == 0.0 {
                continue;
            }
            per_site.push((dbg_serial[k] as f64, dbg_batched[k] as f64, *label));
        }
        per_site.sort_by(|a, b| {
            (b.1 - b.0).partial_cmp(&(a.1 - a.0)).unwrap_or(std::cmp::Ordering::Equal)
        });
        eprintln!(
            "  command buffers by opening site (median of {r} rounds, top 8 by delta).\n  \
             A site marked HOST is a host charge and NOT a command buffer: `by_site` counts \
             both, so this table's total is command_buffers + host_charges and is 160 higher \
             than the `cbs` column above in both arms. Subtracting the HOST rows is what \
             reconciles them.\n  \
             {:<28} {:>10} {:>10} {:>10}",
            "site", "serial", "batched", "delta"
        );
        for (s, b, label) in per_site.iter().take(8) {
            let host = if BridgeCost::is_host_site(label) { " HOST" } else { "" };
            eprintln!(
                "  {:<24}{host:<5} {s:>10.1} {b:>10.1} {:>+10.1}",
                label,
                b - s
            );
        }
        let (ts, tb): (f64, f64) = per_site.iter().fold((0.0, 0.0), |a, x| (a.0 + x.0, a.1 + x.1));
        eprintln!("  {:<29} {ts:>10.1} {tb:>10.1} {:>+10.1}", "TOTAL (cbs + host)", tb - ts);
    }

    // What this test is allowed to assert.
    assert!(
        s_cbs > 0.0 && b_cbs > 0.0,
        "the cost counters read zero on at least one arm ({s_cbs} vs {b_cbs} command buffers), \
         so the samples are not evidence of anything"
    );
    assert!(
        s_gpu > 0.0 && b_gpu > 0.0,
        "the GPU windows read zero on at least one arm ({s_gpu} vs {b_gpu} ms per position); \
         a zero here means the buffers did not report a timed window, not that they were free"
    );
    assert_eq!(
        bit_mismatch, 0,
        "{bit_mismatch} of the {} (round, slot) logits pairs differed between the arms: a cheaper \
         batched arm must not be cheaper by computing something else",
        r * n
    );
}
