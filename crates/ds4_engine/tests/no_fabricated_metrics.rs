//! Regression tests: a bench harness must never FABRICATE a measurement.
//!
//! CPU-only. No Metal, no model, no GPU — these drive `ds4_engine::bench`
//! (pure `std::time`) and assert on the emitted CSV text only.
//!
//! Background (2026-07-14): the A1 validation harness reported "0.013 tok/s"
//! for two different configs. Nothing was measured — every request hit an
//! 1800 s curl timeout and a fallback computed `max_tokens / elapsed`
//! (24/1800 = 0.0133), producing a plausible-looking LIE that nearly drove a
//! wrong engineering conclusion. The tell was identical numbers across configs.
//!
//! `DecodeTimer` has the SAME defect shape: `decode_tok_s` is a bare `f64` that
//! falls back to `0.0` when decode never started or produced no tokens, while
//! its sibling `prefill_tok_s` is a proper `Option<f64>` rendered as "NA".
//! A never-ran decode is therefore written into the results CSV as a real
//! measurement of `0.000` tok/s, indistinguishable from a genuine collapse.
//!
//! CONTRACT under test: "no data" must render as `NA`, never as a number.
//!
//! These tests deliberately assert on `to_csv()` (a string) rather than on the
//! struct fields, so they keep compiling when `decode_tok_s` is widened to
//! `Option<f64>` by the fix.

use ds4_engine::bench::{BenchRow, DecodeTimer};
use std::thread::sleep;
use std::time::Duration;

/// Column index of `decode_tok_s` in `BenchRow::HEADER`.
fn decode_tok_s_col() -> usize {
    BenchRow::HEADER
        .split(',')
        .position(|c| c == "decode_tok_s")
        .expect("HEADER must contain a decode_tok_s column")
}

fn field(csv: &str, col: usize) -> String {
    csv.split(',')
        .nth(col)
        .unwrap_or_else(|| panic!("csv row has no column {col}: {csv:?}"))
        .to_string()
}

/// A run where decode NEVER started (`mark_decode_start` never called) has no
/// decode measurement. Today `DecodeTimer::finish()` hits the `_ => (None, 0.0)`
/// arm (bench.rs:129) and emits `0.000`.
///
/// Wrong conclusion this enables: a harness whose decode loop bailed early
/// (model load failed, session create failed, an early `?`) still appends a row
/// to `results_m4.csv` claiming the engine decoded at 0.000 tok/s — a total
/// collapse that never happened.
#[test]
fn decode_never_started_reports_na_not_zero() {
    let t = DecodeTimer::new("never_started", 0);
    let csv = t.finish().to_csv();
    let got = field(&csv, decode_tok_s_col());
    assert_eq!(
        got, "NA",
        "decode never started, so there is NO decode measurement; \
         expected `NA`, got `{got}` — a fabricated rate. Full row: {csv}"
    );
}

/// A run that started decode but generated ZERO tokens has no decode rate
/// either: `0 tokens / 0.5 s` is arithmetically 0.0 but semantically "the model
/// produced nothing", which is a FAILURE, not a speed.
///
/// Wrong conclusion this enables: an immediate-EOS or all-zero-logits prefill
/// fault (see ds4_server::gen prefill retry loop) yields `decode_tok_s=0.000`
/// in the CSV. `run_m4.sh` then computes ratio = ours/antirez and reports FAIL —
/// blaming a perf regression for what was actually a broken run. Worse, the
/// 0.000 row is appended to `results_m4.csv` BEFORE the gate runs, so it
/// persists in the results history as a real datapoint.
#[test]
fn zero_generated_tokens_reports_na_not_zero() {
    let mut t = DecodeTimer::new("zero_tokens", 0);
    t.mark_decode_start(128);
    sleep(Duration::from_millis(5)); // real elapsed time, but no tick_decode()
    let csv = t.finish().to_csv();
    let got = field(&csv, decode_tok_s_col());
    assert_eq!(
        got, "NA",
        "decode ran for 5 ms but emitted 0 tokens — that is a failed run, not \
         `0.000 tok/s`. Expected `NA`, got `{got}`. Full row: {csv}"
    );
}

/// Same defect on the prefill side of the pair, for completeness: prefill was
/// marked and 0 prompt tokens were declared. `prefill_tok_s` is already an
/// `Option`, but `finish()` maps it to `Some(0.0)` when `prefill_s > 0.0`
/// (bench.rs:106-112) rather than reporting that nothing was prefilled.
///
/// This one is lower severity (a 0-token prefill is a caller bug) but it is the
/// same "conflate no-data with 0" shape and is cheap to hold the line on.
#[test]
fn zero_prompt_tokens_reports_na_not_zero_prefill_rate() {
    let mut t = DecodeTimer::new("zero_prompt", 0);
    t.mark_prefill_start();
    sleep(Duration::from_millis(5));
    t.mark_decode_start(0); // zero prompt tokens
    t.tick_decode();
    let csv = t.finish().to_csv();
    let col = BenchRow::HEADER
        .split(',')
        .position(|c| c == "prefill_tok_s")
        .expect("HEADER must contain prefill_tok_s");
    let got = field(&csv, col);
    assert_eq!(
        got, "NA",
        "0 prompt tokens means nothing was prefilled; expected `NA`, \
         got `{got}` — a fabricated prefill rate. Full row: {csv}"
    );
}

/// ANCHOR (passes today, must keep passing): a real decode with real ticks
/// still produces a real number. The fix must not turn genuine measurements
/// into NA.
#[test]
fn genuine_decode_still_reports_a_number() {
    let mut t = DecodeTimer::new("genuine", 0);
    t.mark_decode_start(10);
    for _ in 0..4 {
        t.tick_decode();
    }
    sleep(Duration::from_millis(10));
    let csv = t.finish().to_csv();
    let got = field(&csv, decode_tok_s_col());
    let rate: f64 = got
        .parse()
        .unwrap_or_else(|_| panic!("expected a numeric decode rate, got `{got}`. Row: {csv}"));
    assert!(
        rate > 0.0 && rate.is_finite(),
        "genuine 4-token decode must report a finite positive rate, got {rate}. Row: {csv}"
    );
}

/// A fabricated number is most detectable when it is IDENTICAL across configs
/// that should differ — that was the tell in the A1 incident. Two runs that
/// both failed must both say NA (not the same fake number twice).
#[test]
fn two_failed_runs_do_not_report_identical_fake_numbers() {
    let a = DecodeTimer::new("cfg_a", 0).finish().to_csv();
    let mut tb = DecodeTimer::new("cfg_b", 1);
    tb.mark_decode_start(64);
    sleep(Duration::from_millis(3));
    let b = tb.finish().to_csv();

    let col = decode_tok_s_col();
    let (fa, fb) = (field(&a, col), field(&b, col));
    assert_eq!(fa, "NA", "failed cfg_a must report NA, got `{fa}`");
    assert_eq!(fb, "NA", "failed cfg_b must report NA, got `{fb}`");
}

/// The CSV must stay schema-compatible after the fix (same column count), so
/// `run_m4.sh`'s `awk -F, '{print $6}'` keeps reading decode_tok_s.
#[test]
fn na_rows_keep_the_antirez_schema_column_count() {
    let csv = DecodeTimer::new("schema", 0).finish().to_csv();
    assert_eq!(
        BenchRow::HEADER.split(',').count(),
        csv.split(',').count(),
        "NA row must keep the antirez column count. Row: {csv}"
    );
}
