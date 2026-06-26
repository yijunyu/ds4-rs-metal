//! DIFFERENTIAL tests across the four wire formats.
//!
//! The server speaks OpenAI chat (`/v1/chat/completions`), OpenAI legacy
//! (`/v1/completions`), Anthropic (`/v1/messages`) and OpenAI Responses
//! (`/v1/responses`). They are four spellings of one logical request, and each has its own
//! `parse_*_request` that independently rebuilds the same `GenReq`. Independent
//! reimplementations of the same rule drift, so the rule is tested by comparing the paths
//! against each other rather than against a hand-written expectation for each.
//!
//! That drift was real: three of the four clamped `max_tokens` AFTER casting to `u32`, so an
//! over-large budget wrapped to 0 and was then floored to 1 — a one-token reply — while
//! `/v1/completions` clamped in `u64` space first and correctly returned the full budget.

use ds4_server::gen::clamp_max_tokens;
use serde_json::{json, Value};

const CTX: u32 = 4096;

/// `max_tokens` each endpoint derives for a given requested budget.
/// `None` for a path that rejects the request outright.
fn max_tokens_per_path(requested: Option<u64>) -> Vec<(&'static str, u32)> {
    let mt = |v: &mut Value, key: &str| {
        if let Some(r) = requested {
            v[key] = json!(r);
        }
    };

    let mut chat = json!({"messages": [{"role": "user", "content": "hi"}]});
    mt(&mut chat, "max_tokens");
    let mut legacy = json!({"prompt": "hi"});
    mt(&mut legacy, "max_tokens");
    let mut messages = json!({"messages": [{"role": "user", "content": "hi"}]});
    mt(&mut messages, "max_tokens");
    let mut responses = json!({"input": "hi"});
    mt(&mut responses, "max_output_tokens");

    let mut out = Vec::new();
    if let Ok((g, _)) = ds4_server::openai::parse_chat_request(&chat, CTX) {
        out.push(("/v1/chat/completions", g.max_tokens));
    }
    if let Ok((g, _)) = ds4_server::openai::parse_completion_request(&legacy, CTX) {
        out.push(("/v1/completions", g.max_tokens));
    }
    if let Ok((g, _)) = ds4_server::anthropic::parse_messages_request(&messages, CTX) {
        out.push(("/v1/messages", g.max_tokens));
    }
    if let Ok((g, _)) = ds4_server::responses::parse_responses_request(&responses, CTX) {
        out.push(("/v1/responses", g.max_tokens));
    }
    out
}

/// A budget larger than the context must clamp to the context on EVERY path.
///
/// Pre-fix, `{"max_tokens": 4294967296}` gave 1 token on `/v1/chat/completions`,
/// `/v1/messages` and `/v1/responses` (`4294967296 as u32 == 0`, then `.max(1)`) and 4032 on
/// `/v1/completions`. A client asking for a large reply silently got a single token, and which
/// behaviour it got depended on the endpoint.
#[test]
fn oversized_max_tokens_clamps_identically_on_every_path() {
    for requested in [
        u64::from(u32::MAX) + 1, // 4294967296 — the exact wrap
        u64::from(u32::MAX),
        1u64 << 40,
        u64::MAX,
        100_000,
        CTX as u64,
    ] {
        let per_path = max_tokens_per_path(Some(requested));
        assert_eq!(
            per_path.len(),
            4,
            "every path should accept max_tokens={requested}"
        );

        let want = CTX - 64; // the whole budget the context allows
        for (path, got) in &per_path {
            assert_eq!(
                *got, want,
                "max_tokens={requested} on {path} gave {got}, expected the context clamp \
                 {want}. Full comparison: {per_path:?}"
            );
        }
    }
}

/// The property the per-endpoint arithmetic violated: asking for more must never get you
/// less. A cast-before-clamp is non-monotone precisely at each 2^32 boundary.
#[test]
fn max_tokens_is_monotone_non_decreasing_in_the_request() {
    let mut requests: Vec<u64> = vec![1, 2, 16, 255, 4031, 4032, 4033, 8192, 100_000];
    // Sweep the neighbourhoods of every 2^32 multiple up to 2^35 — where truncation bites.
    for k in 1..=8u64 {
        let b = k * (1u64 << 32);
        requests.extend([b - 1, b, b + 1]);
    }
    requests.push(u64::MAX);
    requests.sort_unstable();

    for path_idx in 0..4 {
        let mut prev = 0u32;
        let mut prev_req = 0u64;
        for &r in &requests {
            let per_path = max_tokens_per_path(Some(r));
            let (path, got) = per_path[path_idx];
            assert!(
                got >= prev,
                "{path} is non-monotone: max_tokens={prev_req} gave {prev}, \
                 but the LARGER max_tokens={r} gave {got}"
            );
            prev = got;
            prev_req = r;
        }
    }
}

/// Discrimination guard: the tests above must not be satisfiable by returning a constant.
/// A budget the context can honour has to be passed through unchanged, and the four paths
/// still legitimately differ in their DEFAULT when the client says nothing (256 for the
/// legacy completions endpoint, 4096 for the modern three) — a difference this file asserts
/// deliberately so that "make them all agree" cannot be over-applied.
#[test]
fn in_range_budgets_pass_through_and_defaults_stay_per_path() {
    for requested in [1u64, 7, 512, 4031] {
        for (path, got) in max_tokens_per_path(Some(requested)) {
            assert_eq!(
                got, requested as u32,
                "{path} altered an in-range max_tokens={requested}"
            );
        }
    }

    // With CTX = 4096 the modern paths' 4096 default is itself above the ctx-64 ceiling, so it
    // clamps to 4032; the legacy path's 256 default sits below it and passes through. The
    // point is that the defaults are NOT unified — only the clamp is.
    let defaults: Vec<(&str, u32)> = max_tokens_per_path(None);
    assert_eq!(
        defaults,
        vec![
            ("/v1/chat/completions", 4032),
            ("/v1/completions", 256),
            ("/v1/messages", 4032),
            ("/v1/responses", 4032),
        ],
        "per-endpoint DEFAULTS are intentional; only the clamp is shared"
    );
    // Stated without the ctx interaction, so the intent survives a change to CTX.
    let big_ctx = max_tokens_per_path(None)
        .into_iter()
        .map(|(p, _)| p)
        .collect::<Vec<_>>();
    assert_eq!(big_ctx.len(), 4);
    assert_eq!(clamp_max_tokens(None, 4096, 100_000), 4096);
    assert_eq!(clamp_max_tokens(None, 256, 100_000), 256);
}

/// The shared helper's own contract, including the boundary the endpoints kept getting wrong.
#[test]
fn clamp_max_tokens_contract() {
    assert_eq!(
        clamp_max_tokens(Some(0), 4096, CTX),
        1,
        "0 floors to 1, never 0"
    );
    assert_eq!(clamp_max_tokens(Some(1), 4096, CTX), 1);
    assert_eq!(clamp_max_tokens(Some(4031), 4096, CTX), 4031);
    assert_eq!(clamp_max_tokens(Some(4032), 4096, CTX), 4032);
    assert_eq!(
        clamp_max_tokens(Some(4033), 4096, CTX),
        4032,
        "clamps at ctx-64"
    );
    assert_eq!(
        clamp_max_tokens(None, 256, CTX),
        256,
        "default is used, then clamped"
    );
    assert_eq!(
        clamp_max_tokens(None, 99_999, CTX),
        4032,
        "a large default clamps too"
    );
    // The wrap that started this.
    assert_eq!(
        clamp_max_tokens(Some(u64::from(u32::MAX) + 1), 4096, CTX),
        4032
    );
    assert_eq!(clamp_max_tokens(Some(u64::MAX), 4096, CTX), 4032);
    // Degenerate contexts must not underflow or produce 0.
    for tiny in [0u32, 1, 63, 64, 65] {
        let got = clamp_max_tokens(Some(1_000_000), 4096, tiny);
        assert!(got >= 1, "ctx={tiny} produced {got}");
    }
}
