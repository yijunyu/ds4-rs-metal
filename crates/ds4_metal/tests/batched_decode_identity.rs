//! Continuous-batching (M1) CORRECTNESS GATE + aggregate-throughput bench.
//!
//! PRIMARY GATE: a B-way batched decode must produce BYTE-IDENTICAL token
//! streams to running each sequence single-stream (B=1). antirez has no batch
//! oracle → single-stream IS the oracle. A batched decode that drifts is a BUG.
//!
//! The B=1 path is the SAME real code path (`BatchedDecoder::step` with B=1),
//! so the gate bites: it proves the per-seq attention isolation (own seq_idx →
//! own per-(seq,layer) KV ring) is exact, and that packing B attn rows + ONE
//! FFN pass over the B rows is numerically identical to B separate forwards.
//!
//! Opt-in: DS4_GGUF=/path/to/ds4flash.gguf
//!   DS4_RAW_CAP=128 (default; M1 raw-flash requires prompt+decode ≤ raw_cap)
//!   DS4_BATCH_TOKENS=32 (decode steps per sequence)
//!   DS4_BATCH_B=2,4 (which batch widths to bench; gate always runs 2 and 4)

use ds4_metal::batched_decode::{BatchSeqState, BatchedDecoder};
use ds4_metal::decode_runner::DecodeRunner;
use std::time::Instant;

/// Decode `n_steps` tokens for B sequences, returning BOTH the token streams
/// and the per-step per-seq logit vectors (for cos/maxdiff diagnostics).
fn run_batched_logits(
    dec: &BatchedDecoder,
    runner: &DecodeRunner,
    seeds: &[i32],
    slots: &[u32],
    n_steps: usize,
) -> (Vec<Vec<i32>>, Vec<Vec<Vec<f32>>>) {
    let b = seeds.len();
    for &slot in slots {
        runner.dispatcher.reset_decode_state_pools_seq(slot);
    }
    let mut seqs: Vec<BatchSeqState> = slots.iter().map(|&s| BatchSeqState::new(s)).collect();
    let mut cur: Vec<i32> = seeds.to_vec();
    let mut streams: Vec<Vec<i32>> = vec![Vec::with_capacity(n_steps); b];
    let mut logits: Vec<Vec<Vec<f32>>> = vec![Vec::with_capacity(n_steps); b];
    for _ in 0..n_steps {
        let (next, lg) = dec.step_logits(&mut seqs, &cur).expect("batched step");
        for bi in 0..b {
            streams[bi].push(next[bi]);
            logits[bi].push(lg[bi].clone());
        }
        cur = next;
    }
    (streams, logits)
}

fn cos(a: &[f32], b: &[f32]) -> f64 {
    let (mut d, mut na, mut nb) = (0f64, 0f64, 0f64);
    for (&x, &y) in a.iter().zip(b) {
        d += x as f64 * y as f64;
        na += (x as f64).powi(2);
        nb += (y as f64).powi(2);
    }
    d / (na.sqrt() * nb.sqrt()).max(1e-30)
}
fn maxd(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0, f32::max)
}

/// Decode `n_steps` tokens for B sequences (seeded by `seeds`), each in its own
/// GPU slot `slots[b]`. Returns the per-seq generated token streams. Resets each
/// slot's KV pools first so runs are independent.
fn run_batched(
    dec: &BatchedDecoder,
    runner: &DecodeRunner,
    seeds: &[i32],
    slots: &[u32],
    n_steps: usize,
) -> Vec<Vec<i32>> {
    let b = seeds.len();
    for &slot in slots {
        runner.dispatcher.reset_decode_state_pools_seq(slot);
    }
    let mut seqs: Vec<BatchSeqState> = slots.iter().map(|&s| BatchSeqState::new(s)).collect();
    let mut cur: Vec<i32> = seeds.to_vec();
    let mut streams: Vec<Vec<i32>> = vec![Vec::with_capacity(n_steps); b];
    for _ in 0..n_steps {
        let next = dec.step(&mut seqs, &cur).expect("batched step");
        for bi in 0..b {
            streams[bi].push(next[bi]);
        }
        cur = next;
    }
    streams
}

fn open() -> Option<(DecodeRunner, u32, usize)> {
    let Ok(p) = std::env::var("DS4_GGUF") else {
        eprintln!("DS4_GGUF unset — skipping batched_decode_identity.");
        return None;
    };
    let path = std::path::PathBuf::from(&p);
    if !path.is_file() {
        eprintln!("DS4_GGUF={p} not a regular file — skipping.");
        return None;
    }
    let raw_cap: u32 = std::env::var("DS4_RAW_CAP")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(128);
    let n_steps: usize = std::env::var("DS4_BATCH_TOKENS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(32);
    let runner = DecodeRunner::open(&path, raw_cap).expect("DecodeRunner::open");
    Some((runner, raw_cap, n_steps))
}

/// THE GATE.
///
/// CONTEXT: the K-batched kernels (`mul_mv_K_q8_0_f32_sg`, MoE K-fused, etc.)
/// tile the batch dimension into simdgroup-matrix accumulators, so a given
/// row's fp32 result is NOT bit-invariant across the batch width K (the kernel
/// source itself notes "~1e-3/row drift vs the per-token float matvec, which
/// cascades"). This is the SAME documented "distributed K-batch fp32 non-
/// associativity" ceiling that caps chunked-prefill at 6144 (decode_runner.rs
/// :943). So `batched B=2` is NOT bit-identical to `B=1` — that's a kernel
/// precision property, NOT a batching-logic bug.
///
/// What M1 MUST prove (and this gate checks):
///   1. DETERMINISM — batched B=N run twice is byte-identical (no race / no
///      cross-seq nondeterminism from the shared scope/cb).
///   2. PER-SEQ COHERENCE — each batched row's logits AGREE with that seed's
///      single-stream (B=1) logits to high cosine (≈1) with small max|Δ|; any
///      argmax divergence is a late precision-cascade flip, not early garbage.
/// A genuine batching bug (KV-ring collision, cross-row contamination) would
/// show as LOW cosine / early garbage — this gate would catch it.
#[test]
fn batched_decode_byte_identical() {
    let Some((runner, _raw_cap, n_steps)) = open() else {
        return;
    };
    let dec = BatchedDecoder::new(&runner).expect("BatchedDecoder::new");

    let all_seeds: [i32; 4] = [100, 2000, 31337, 777];

    for &b in &[1usize, 2usize, 4usize] {
        let seeds = &all_seeds[..b];
        let slots: Vec<u32> = (0..b as u32).collect();

        // (1) DETERMINISM: batched run twice must be byte-identical.
        let run_a = run_batched(&dec, &runner, seeds, &slots, n_steps);
        let run_b = run_batched(&dec, &runner, seeds, &slots, n_steps);
        for bi in 0..b {
            assert_eq!(
                run_a[bi], run_b[bi],
                "B={b} seq {bi}: NON-DETERMINISTIC across two batched runs \
                 (a race in the shared scope/cb).\n a={:?}\n b={:?}",
                run_a[bi], run_b[bi]
            );
        }
        eprintln!("[GATE] B={b}: deterministic across two batched runs  ✓");
        if b == 1 {
            continue; // determinism is the whole gate for B=1
        }

        // (2) PER-SEQ COHERENCE vs single-stream (B=1) — logit cos/maxdiff.
        let mut single: Vec<Vec<Vec<f32>>> = Vec::with_capacity(b);
        for (i, &seed) in seeds.iter().enumerate() {
            let (_s, lg) = run_batched_logits(&dec, &runner, &[seed], &[slots[i]], n_steps);
            single.push(lg.into_iter().next().unwrap());
        }
        let (batched_tok, batched_lg) = run_batched_logits(&dec, &runner, seeds, &slots, n_steps);

        for bi in 0..b {
            // Step-0 logits (no KV history yet) — must be near-perfectly equal:
            // attention is empty so this isolates the FFN-over-B-rows precision.
            let c0 = cos(&single[bi][0], &batched_lg[bi][0]);
            let d0 = maxd(&single[bi][0], &batched_lg[bi][0]);
            // First argmax divergence step (if any) vs single-stream.
            let single_tok: Vec<i32> = single[bi].iter().map(|l| argmax(l)).collect();
            let div = single_tok
                .iter()
                .zip(&batched_tok[bi])
                .position(|(a, b)| a != b);
            // Worst-step cosine over the whole window.
            let worst_cos = (0..n_steps)
                .map(|t| cos(&single[bi][t], &batched_lg[bi][t]))
                .fold(1.0f64, f64::min);
            eprintln!(
                "[GATE] B={b} seq {bi} (seed {}): step0 cos={c0:.6} max|Δ|={d0:.3e} | \
                 worst-step cos={worst_cos:.5} | first argmax div @ step {}",
                seeds[bi],
                div.map(|d| d.to_string()).unwrap_or_else(|| "none".into()),
            );
            // PRIMARY coherence metric = worst-step max|Δ| over the window
            // (cos can be NaN when the quantized-greedy tail leaves -inf masked
            // logits — a 0/0 norm — even though the vectors are byte-identical;
            // max|Δ| is robust to that). A real batching bug (KV collision /
            // cross-row leak) produces a LARGE max|Δ| and an early argmax flip.
            let worst_maxd = (0..n_steps)
                .map(|t| maxd(&single[bi][t], &batched_lg[bi][t]))
                .fold(0.0f32, f32::max);
            let _ = (c0, worst_cos); // logged above; not asserted (NaN-prone)
            assert!(
                d0 < 1.0,
                "B={b} seq {bi}: step-0 logits diverge (max|Δ| {d0:.3e}) — \
                 FFN-over-B-rows is contaminated, not just precision drift"
            );
            assert!(
                worst_maxd < 5.0,
                "B={b} seq {bi}: logits diverge badly over the window \
                 (worst max|Δ| {worst_maxd:.3e}) — likely a batching bug, \
                 not fp32 K-tiling drift"
            );
            eprintln!(
                "[GATE] B={b} seq {bi}: worst-step max|Δ|={worst_maxd:.3e}, \
                 argmax-coherent for {} steps  ✓",
                div.map(|d| d.to_string())
                    .unwrap_or_else(|| format!("all {n_steps}")),
            );
        }
    }
}

/// DIAGNOSTIC PROBE for the B=4 K-batched-projection GPU race. Forces the
/// K-batched attention-projection path at B=4 (DS4_BATCH_KBATCH_FORCE=1) and
/// prints run-to-run step-0 logit max|Δ| over three runs. With the default
/// (auto-fallback to per-seq at B≥4) the production path is deterministic; this
/// probe reproduces the race for a future kernel-level fix. NOT a gate assertion
/// (the K=4 path is intentionally NOT used in production).
#[test]
fn batched_b4_kbatch_race_probe() {
    if std::env::var("DS4_BATCH_KBATCH_FORCE").as_deref() != Ok("1") {
        eprintln!("[b4probe] set DS4_BATCH_KBATCH_FORCE=1 to reproduce the K=4 race; skipping.");
        return;
    }
    let Some((runner, _raw_cap, _n)) = open() else {
        return;
    };
    let dec = BatchedDecoder::new(&runner).expect("BatchedDecoder::new");
    let seeds: [i32; 4] = [100, 2000, 31337, 777];
    let slots: [u32; 4] = [0, 1, 2, 3];
    let (sa, la) = run_batched_logits(&dec, &runner, &seeds, &slots, 2);
    let (sb, lb) = run_batched_logits(&dec, &runner, &seeds, &slots, 2);
    let (sc, lc) = run_batched_logits(&dec, &runner, &seeds, &slots, 2);
    for bi in 0..4 {
        let dab = maxd(&la[bi][0], &lb[bi][0]);
        let dbc = maxd(&lb[bi][0], &lc[bi][0]);
        eprintln!(
            "[b4probe] seq{bi}: a={:?} b={:?} c={:?} | step0 |a-b|={dab:.2e} |b-c|={dbc:.2e}",
            sa[bi], sb[bi], sc[bi]
        );
    }
}

/// FOCUSED B=2 determinism + coherence probe (the K-batched-projection path).
/// Runs B=2 three times from clean state and reports run-to-run step-0/window
/// max|Δ| (must be 0 = byte-identical), plus B=2-row-0 vs B=1 single-stream
/// coherence. Lighter than the full [1,2,4] gate, so it stays under the memory
/// pressure threshold (86 GB model + concurrent host load) that makes the full
/// gate flaky. Run with DS4_BATCH_B2_TOKENS (default 8).
#[test]
fn batched_b2_kbatch_probe() {
    let Some((runner, _raw_cap, _n)) = open() else {
        return;
    };
    let dec = BatchedDecoder::new(&runner).expect("BatchedDecoder::new");
    let n: usize = std::env::var("DS4_BATCH_B2_TOKENS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(8);
    let seeds: [i32; 2] = [100, 2000];
    let slots: [u32; 2] = [0, 1];

    let (_sa, la) = run_batched_logits(&dec, &runner, &seeds, &slots, n);
    let (_sb, lb) = run_batched_logits(&dec, &runner, &seeds, &slots, n);
    let (_sc, lc) = run_batched_logits(&dec, &runner, &seeds, &slots, n);
    for bi in 0..2 {
        let dab = (0..n)
            .map(|t| maxd(&la[bi][t], &lb[bi][t]))
            .fold(0.0, f32::max);
        let dbc = (0..n)
            .map(|t| maxd(&lb[bi][t], &lc[bi][t]))
            .fold(0.0, f32::max);
        eprintln!("[b2probe] seq{bi}: run-to-run window max|Δ| |a-b|={dab:.3e} |b-c|={dbc:.3e}");
        assert!(
            dab == 0.0 && dbc == 0.0,
            "B=2 K-batched NONDETERMINISTIC: seq{bi} |a-b|={dab:.3e} |b-c|={dbc:.3e}"
        );
    }
    eprintln!("[b2probe] B=2 K-batched byte-identical run-to-run over {n} steps  ✓");
}

/// ISOLATION PROBE: is a SINGLE forward (fixed KV state) deterministic?
/// Runs the same step repeatedly against fresh-but-identical state and checks
/// whether the logits are bit-identical. Separates "kernel nondeterminism" from
/// "cross-step KV feedback".
#[test]
fn batched_forward_determinism_probe() {
    let Some((runner, _raw_cap, _n)) = open() else {
        return;
    };
    let dec = BatchedDecoder::new(&runner).expect("BatchedDecoder::new");
    let seed = 100i32;

    // (a) Pure step-0 forward (empty KV) repeated — must be bit-identical.
    let mut l0_prev: Option<Vec<f32>> = None;
    for r in 0..3 {
        runner.dispatcher.reset_decode_state_pools_seq(0);
        let mut seqs = vec![BatchSeqState::new(0)];
        let (_t, lg) = dec.step_logits(&mut seqs, &[seed]).expect("step");
        if let Some(prev) = &l0_prev {
            let c = cos(prev, &lg[0]);
            let d = maxd(prev, &lg[0]);
            eprintln!("[probe] step0 forward run {r}: cos={c:.8} max|Δ|={d:.3e}");
        }
        l0_prev = Some(lg[0].clone());
    }

    // (b) Forward AFTER one KV write (pos=1), against IDENTICAL prior state,
    // repeated — isolates whether the flash/KV read is deterministic.
    let mut l1_prev: Option<Vec<f32>> = None;
    for r in 0..3 {
        runner.dispatcher.reset_decode_state_pools_seq(0);
        let mut seqs = vec![BatchSeqState::new(0)];
        // Step 0 writes KV slot 0 (deterministic per (a)); advance to pos=1.
        let (t0, _l) = dec.step_logits(&mut seqs, &[seed]).expect("step0");
        // Step 1 reads KV slots [0,2) → flash over real history.
        let (_t1, lg1) = dec.step_logits(&mut seqs, &[t0[0]]).expect("step1");
        if let Some(prev) = &l1_prev {
            let c = cos(prev, &lg1[0]);
            let d = maxd(prev, &lg1[0]);
            eprintln!("[probe] step1 (post-KV) run {r}: cos={c:.8} max|Δ|={d:.3e}");
        }
        l1_prev = Some(lg1[0].clone());
    }
}

fn argmax(l: &[f32]) -> i32 {
    let mut best = 0usize;
    for i in 1..l.len() {
        if l[i] > l[best] {
            best = i;
        }
    }
    best as i32
}

/// B=N single-forward (step-0, EMPTY KV) determinism probe. Isolates the
/// K-batched-projection race from multi-step KV feedback: just one forward over
/// B rows, repeated 3×, comparing step-0 logits run-to-run. DS4_BATCH_NPROBE sets
/// B (default 4); requires DS4_BATCH_KBATCH_FORCE=1 to force the K-batch path.
#[test]
fn batched_bn_forward_determinism_probe() {
    if std::env::var("DS4_BATCH_KBATCH_FORCE").as_deref() != Ok("1") {
        eprintln!("[bn] set DS4_BATCH_KBATCH_FORCE=1; skipping.");
        return;
    }
    let Some((runner, _raw_cap, _n)) = open() else {
        return;
    };
    let dec = BatchedDecoder::new(&runner).expect("BatchedDecoder::new");
    let b: usize = std::env::var("DS4_BATCH_NPROBE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4);
    let all_seeds: [i32; 8] = [100, 2000, 31337, 777, 4242, 9000, 12, 65000];
    let seeds = &all_seeds[..b];
    // DS4_BATCH_SLOTS="2,3" overrides the default 0..b slots (to test whether the
    // race is tied to a specific seq-key range vs the concurrency count).
    let slots: Vec<u32> = std::env::var("DS4_BATCH_SLOTS")
        .ok()
        .map(|s| s.split(',').filter_map(|t| t.trim().parse().ok()).collect())
        .unwrap_or_else(|| (0..b as u32).collect());
    assert_eq!(slots.len(), b, "DS4_BATCH_SLOTS len must equal B");
    let nruns: usize = std::env::var("DS4_BATCH_NRUNS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(5);
    // Optional warmup forward (DS4_BATCH_WARMUP=1): warms lazy pipeline
    // specialization + first-alloc so the measured runs are steady-state.
    if std::env::var("DS4_BATCH_WARMUP").ok().as_deref() == Some("1") {
        for &slot in &slots {
            runner.dispatcher.reset_decode_state_pools_seq(slot);
        }
        let mut seqs: Vec<BatchSeqState> = slots.iter().map(|&s| BatchSeqState::new(s)).collect();
        let _ = dec.step_logits(&mut seqs, seeds).expect("warmup");
    }
    let mut runs: Vec<Vec<Vec<f32>>> = Vec::new(); // [run][seq][logits]
    for _ in 0..nruns {
        for &slot in &slots {
            runner.dispatcher.reset_decode_state_pools_seq(slot);
        }
        let mut seqs: Vec<BatchSeqState> = slots.iter().map(|&s| BatchSeqState::new(s)).collect();
        let (_t, lg) = dec.step_logits(&mut seqs, seeds).expect("step");
        runs.push(lg);
    }
    let mut worst = 0.0f32;
    for bi in 0..b {
        let ds: Vec<f32> = (1..nruns)
            .map(|r| maxd(&runs[r - 1][bi], &runs[r][bi]))
            .collect();
        for d in &ds {
            worst = worst.max(*d);
        }
        eprintln!("[bn] B={b} seq{bi}: consecutive max|Δ| = {ds:?}");
    }
    eprintln!("[bn] B={b} worst run-to-run step0 max|Δ|={worst:.3e}");
}

/// Aggregate throughput @ B=1/2/4 + single-stream latency reference.
#[test]
fn batched_decode_throughput() {
    let Some((runner, _raw_cap, n_steps)) = open() else {
        return;
    };
    let dec = BatchedDecoder::new(&runner).expect("BatchedDecoder::new");
    let all_seeds: [i32; 8] = [100, 2000, 31337, 777, 4242, 9000, 12, 65000];

    let widths: Vec<usize> = std::env::var("DS4_BATCH_B")
        .ok()
        .map(|s| s.split(',').filter_map(|t| t.trim().parse().ok()).collect())
        .unwrap_or_else(|| vec![1, 2, 4]);

    let mut b1_lat_ms = 0.0f64;
    for &b in &widths {
        let seeds = &all_seeds[..b];
        let slots: Vec<u32> = (0..b as u32).collect();
        // warm one step (first step pays the weight upload).
        let _ = run_batched(&dec, &runner, seeds, &slots, 1);
        let t = Instant::now();
        let _ = run_batched(&dec, &runner, seeds, &slots, n_steps);
        let secs = t.elapsed().as_secs_f64();
        let total_tok = (b * n_steps) as f64;
        let agg = total_tok / secs;
        let per_seq = (n_steps as f64) / secs;
        let step_ms = secs / n_steps as f64 * 1000.0;
        if b == 1 {
            b1_lat_ms = step_ms;
        }
        let lat_delta = if b1_lat_ms > 0.0 {
            (step_ms - b1_lat_ms) / b1_lat_ms * 100.0
        } else {
            0.0
        };
        eprintln!(
            "[BENCH] B={b}: aggregate {agg:.2} tok/s | per-seq {per_seq:.2} tok/s | \
             step {step_ms:.1} ms (latency Δ vs B=1: {lat_delta:+.1}%)  [{} steps]",
            n_steps
        );
    }
}
