//! Generation core: drives `DecodeSession` (prefill + sample loop), detokenizes
//! incrementally, splits reasoning vs content, and pushes [`GenEvent`]s to an
//! `emit` callback. Synchronous (runs on the single Metal thread).

use crate::backend::decode_runner::{DecodeRunner, DecodeSession};
use crate::backend::sampling::{sample, SampleParams, SampleRng};
use crate::backend::AnyRunner;
#[cfg(feature = "metal")]
use crate::backend::{Bf16DecodeRunner, Bf16DecodeSession};
#[cfg(feature = "metal")]
use crate::backend::{GlmDecodeRunner, GlmDecodeSession};
#[cfg(feature = "metal")]
use crate::backend::{LagunaDecodeRunner, LagunaDecodeSession};
#[cfg(feature = "metal")]
use crate::backend::{QwenDecodeRunner, QwenDecodeSession};
#[cfg(feature = "metal")]
use crate::backend::{Inkling2DecodeRunner, Inkling2DecodeSession};
use crate::backend::{V41DecodeRunner, V41DecodeSession};
use ds4_metal::v41_runner::V41PrefillSnapshot;
#[cfg(feature = "llamacpp")]
use crate::llamacpp::{LlamaRunner, LlamaSession, SpecSession};
use ds4_engine::tokenizer::{ChatMessage, SpecialTokens, StreamingDecoder, ThinkMode, Vocab};

use crate::tools_dsml::{ToolCall, ToolScanner};
use std::time::Instant;

/// Clamp a client-requested token budget to what the context window allows.
///
/// One helper for all four wire formats, because doing this arithmetic per-endpoint got it
/// wrong on three of them. `/v1/chat/completions`, `/v1/messages` and `/v1/responses` each
/// cast to `u32` and clamped afterwards:
///
/// ```ignore
/// let requested = ...as_u64().unwrap_or(4096) as u32;   // 4294967296 as u32 == 0
/// let max_tokens = requested.min(ctx.saturating_sub(64)).max(1);   // == 1
/// ```
///
/// so `{"max_tokens": 4294967296}` truncated to 0 and then floored to **1 token**, silently
/// turning an over-large budget into a one-token reply. `/v1/completions` (openai.rs) did the
/// `min` in `u64` space *before* the cast and correctly yielded `ctx-64`, so the same logical
/// request produced a full-context budget on one endpoint and 1 token on the other three.
///
/// Clamping before the cast is what makes the cast lossless, and it is the only reading that
/// is monotone in `requested`: asking for more must never get you less.
pub fn clamp_max_tokens(requested: Option<u64>, default: u64, ctx: u32) -> u32 {
    requested
        .unwrap_or(default)
        .min(ctx.saturating_sub(64) as u64)
        .max(1) as u32
}

/// A parsed generation request (wire-agnostic).
pub struct GenReq {
    pub messages: Vec<(String, String)>, // (role, content)
    pub params: SampleParams,
    pub seed: u64,
    pub max_tokens: u32,
    pub think: ThinkMode,
    pub stop: Vec<String>,
    pub tools: Option<String>,
}

/// Streamed generation output.
pub enum GenEvent {
    Reasoning(String),
    Content(String),
    ToolCalls(Vec<ToolCall>),
    /// Emitted once, right after prefill: prompt token count is known while
    /// completion is still 0. Lets streaming clients (the app) show prefill tok/s
    /// as soon as the first token arrives.
    Prefilled {
        prompt_tokens: usize,
    },
    Done {
        finish_reason: String,
        prompt_tokens: usize,
        completion_tokens: usize,
    },
    Error(String),
}

/// Run one generation, invoking `emit` for each event. Dispatches to the
/// engine-specific loop by runner architecture (DeepSeek-V4 or GLM-5.2). If
/// `emit` returns `Err` (e.g. the client disconnected), generation aborts early.
/// Phase-1 instrumentation for cross-request KV prefix reuse
/// (`docs/design/KV_PREFIX_REUSE_PLAN.md`). **Measures only — changes nothing.**
///
/// Agent clients are stateless: every turn resends the whole conversation, so each prompt
/// should be the previous prompt plus the new tail. This records how much of each prompt is a
/// prefix of the PREVIOUS one — i.e. exactly how much prefill a cross-request cache could have
/// skipped. The point is to answer, before building anything, whether a real session actually
/// presents a long stable prefix: if a harness perturbs its prefix every turn, `reusable%`
/// stays low and there is no win to chase.
///
/// Compares against the previous PROMPT only, not prompt+generated. That is the conservative
/// figure: reusing the reply's KV as well would depend on the reply re-tokenizing identically
/// through the chat template, which is a separate question and not what phase 1 is measuring.
///
/// ON by default; `DS4_KV_PREFIX_STATS=0` silences it. One line per request is
/// cheap, and the measurement is worthless if it has to be switched on before the
/// session you wanted to measure — the interesting event (an agent upgrading and
/// invalidating every cached prefix) is not one you can schedule.
///
/// ## Why hashes and not just the LCP
///
/// `common` alone says reuse collapsed; it never says WHY. The two causes need
/// opposite responses:
///
///   * the tail grew — normal, and `common` stays high;
///   * the HEAD changed — an agent version string, a date, a session id near
///     token 0 — and then `common` collapses to near zero while the prompt is
///     otherwise identical. Claude Code carries its version at token 0, so a
///     client upgrade invalidates every cached prefix at once.
///
/// `head` (first 32 tokens) and `prefix` (first 512) are hashed separately so the
/// two are distinguishable in the log without keeping prompts around: if `head`
/// changed and `common` collapsed, that is an upgrade, and the fix is prompt
/// normalisation rather than a bigger cache. Grouping requests by `prefix` also
/// shows how many distinct prefix families one session presents.
fn observe_prompt_prefix(prompt: &[i32]) {
    if std::env::var("DS4_KV_PREFIX_STATS").ok().as_deref() == Some("0") {
        return;
    }
    /// FNV-1a over the token ids. Not cryptographic and does not need to be — it
    /// identifies a prefix within one log, nothing more.
    fn hash(toks: &[i32]) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for t in toks {
            for b in t.to_le_bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        h
    }
    const HEAD: usize = 32;
    const PREFIX: usize = 512;

    // The worker is single-threaded, but a Mutex keeps this sound if that ever changes.
    static PREV: std::sync::Mutex<Vec<i32>> = std::sync::Mutex::new(Vec::new());
    let mut prev = PREV.lock().unwrap_or_else(|e| e.into_inner());
    let common = prev.iter().zip(prompt).take_while(|(a, b)| a == b).count();
    let pct = if prompt.is_empty() {
        0.0
    } else {
        100.0 * common as f64 / prompt.len() as f64
    };
    let head = hash(&prompt[..prompt.len().min(HEAD)]);
    let prefix = hash(&prompt[..prompt.len().min(PREFIX)]);
    let prev_head = hash(&prev[..prev.len().min(HEAD)]);
    // Naming the case in the line itself, so a reader does not have to reconstruct
    // it from three numbers.
    let verdict = if prev.is_empty() {
        "first"
    } else if head != prev_head {
        "HEAD-CHANGED"
    } else if common >= prev.len() {
        "extends"
    } else {
        "diverged"
    };
    eprintln!(
        "ds4-kvstats: prompt={} prev={} common={common} reusable={pct:.1}% would_prefill={} \
         head={head:016x} prefix={prefix:016x} {verdict}",
        prompt.len(),
        prev.len(),
        prompt.len().saturating_sub(common),
    );
    prev.clear();
    prev.extend_from_slice(prompt);
}

/// One prefilled V4.1 session, keyed by the exact token sequence it walked.
///
/// The four-slot harness sends the same 1019-token prompt four times, and each
/// repeat costs a full per-position prefill (~180 s). A hit clones the host
/// state and replays only the engram, which is host work, so the three repeats
/// after the first become decode-length rather than prompt-length. One entry is
/// deliberate: this is a serving convenience, not a general prefix tree, and a
/// single slot cannot grow without bound.
/// Two snapshots per cache entry: the whole built prompt (an exact repeat, which
/// is the four-slot case) and the prompt WITHOUT the chat template's closing
/// assistant turn. The second is what makes `A` reusable by `A + tail`: the
/// template appends `[assistant, think_*]` to every prompt, so `A` ends with
/// two tokens that `A + tail` does not have at that position. Keying on the
/// content tokens and snapshotting BEFORE those two is the fix; the full
/// snapshot keeps the exact-repeat path free of a tail prefill.
#[cfg(feature = "metal")]
struct V41PrefixEntry {
    full: Vec<i32>,
    full_snap: V41PrefillSnapshot,
    content: Vec<i32>,
    content_snap: V41PrefillSnapshot,
}

/// Where `DS4_V41_PREFIX_DISK` keeps the snapshot for `prompt`, or None when
/// the variable is unset. Named by an FNV-1a hash of the token ids.
#[cfg(feature = "metal")]
fn v41_disk_snapshot_path(prompt: &[i32]) -> Option<std::path::PathBuf> {
    let dir = std::env::var_os("DS4_V41_PREFIX_DISK")?;
    let mut h: u64 = 0xcbf29ce484222325;
    for t in prompt {
        for b in t.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    let dir = std::path::PathBuf::from(dir);
    let _ = std::fs::create_dir_all(&dir);
    Some(dir.join(format!("v41-prefix-{h:016x}-{}.snap", prompt.len())))
}

#[cfg(feature = "metal")]
static V41_PREFIX_CACHE: std::sync::Mutex<Option<V41PrefixEntry>> = std::sync::Mutex::new(None);

pub fn generate<F>(
    runner: &AnyRunner,
    vocab: &Vocab,
    st: &SpecialTokens,
    req: &GenReq,
    emit: &mut F,
) -> std::io::Result<()>
where
    F: FnMut(GenEvent) -> std::io::Result<()>,
{
    match runner {
        AnyRunner::Ds(r) => generate_ds(r, vocab, st, req, emit),
        #[cfg(feature = "metal")]
        AnyRunner::Glm(r) => generate_glm(r, vocab, st, req, emit),
        #[cfg(feature = "metal")]
        AnyRunner::Laguna(r) => generate_laguna(r, vocab, st, req, emit),
        #[cfg(feature = "metal")]
        AnyRunner::Qwen(r) => generate_qwen(r, vocab, st, req, emit),
        #[cfg(feature = "metal")]
        AnyRunner::Inkling(r) => generate_inkling2(r, vocab, st, req, emit),
        #[cfg(feature = "metal")]
        AnyRunner::Ds41(r) => generate_ds41(r, vocab, st, req, emit),
        #[cfg(feature = "metal")]
        AnyRunner::Bf16(r) => generate_bf16(r, vocab, st, req, emit),
        #[cfg(feature = "llamacpp")]
        AnyRunner::Llama(r) => generate_llama(r, vocab, st, req, emit),
    }
}

/// Emit the `ds4-profile:` line. Call on EVERY exit path.
///
/// This used to be an inline block AFTER both decode loops, so the four early returns (prefill
/// failure + three `decode step: {e}` returns) threw the numbers away — on precisely the run
/// you need them for: a GPU fault, a ChunkZeroFault, an OOM. Same shape as d5b603dc7, which had
/// to stop prefill tok/s vanishing on long/interrupted prefills; telemetry that disappears
/// exactly when the run goes wrong is worse than none, because its absence reads as "nothing
/// to see".
///
/// `outcome` distinguishes a completed run from a faulted one so a truncated `gen=` is not
/// mistaken for a slow model. NOTE: a Drop guard would be strictly stronger (a future early
/// return cannot forget to call this); that needs the counters behind Cells and is deferred.
#[allow(clippy::too_many_arguments)]
fn emit_profile(
    profile: bool,
    outcome: &str,
    prompt_tokens: usize,
    completion_tokens: usize,
    tokenize_us: u128,
    prefill_us: u128,
    t_step: u128,
    t_sample: u128,
    t_emit: u128,
) {
    if !profile {
        return;
    }
    if completion_tokens == 0 {
        // Don't divide by max(1) and print per-token timings for a run that produced nothing.
        eprintln!(
            "ds4-profile: [{outcome}] prompt={prompt_tokens}tok gen=0tok | \
             tokenize={:.1}ms prefill={:.1}ms | no per-token timings (nothing decoded)",
            tokenize_us as f64 / 1e3,
            prefill_us as f64 / 1e3,
        );
        return;
    }
    let n = completion_tokens as f64;
    eprintln!(
        "ds4-profile: [{outcome}] prompt={prompt_tokens}tok gen={completion_tokens}tok | \
         tokenize={:.1}ms prefill={:.1}ms | per-tok: step(engine)={:.2}ms \
         sample(service)={:.2}ms emit(service)={:.2}ms | \
         service-total={:.2}ms/tok ({:.1}%)",
        tokenize_us as f64 / 1e3,
        prefill_us as f64 / 1e3,
        t_step as f64 / 1e3 / n,
        t_sample as f64 / 1e3 / n,
        t_emit as f64 / 1e3 / n,
        (t_sample + t_emit) as f64 / 1e3 / n,
        (t_sample + t_emit) as f64 / (t_sample + t_emit + t_step).max(1) as f64 * 100.0,
    );
}

/// DeepSeek-V4 generation loop (with optional DSpark speculative decode).
fn generate_ds<F>(
    runner: &DecodeRunner,
    vocab: &Vocab,
    st: &SpecialTokens,
    req: &GenReq,
    emit: &mut F,
) -> std::io::Result<()>
where
    F: FnMut(GenEvent) -> std::io::Result<()>,
{
    let msgs: Vec<ChatMessage> = req
        .messages
        .iter()
        .map(|(r, c)| ChatMessage {
            role: r,
            content: c,
        })
        .collect();
    // DS4_SERVER_PROFILE=1 → per-request engine-vs-service timing breakdown on
    // stderr. tokenize/prefill once; then per-token sample (service) / emit
    // (detok+split+scan+SSE, service) / step (engine GPU forward).
    let profile = std::env::var("DS4_SERVER_PROFILE").ok().as_deref() == Some("1");
    let (mut t_sample, mut t_emit, mut t_step) = (0u128, 0u128, 0u128);

    let t0 = Instant::now();
    let prompt = vocab.build_chat_prompt(st, &msgs, req.think, req.tools.as_deref());
    observe_prompt_prefix(&prompt);
    let prompt_tokens = prompt.len();
    let tokenize_us = t0.elapsed().as_micros();

    let t1 = Instant::now();
    // Prefill with silent-GPU-cb-fault recovery. Two fault modes, both the same
    // underlying transient cb fault (Metal completes with status!=Error but garbage):
    //   (a) CHUNK prefill's ChunkZeroFault guard returns Err ("chunk-prefill layer N
    //       COMP region all-zero … GPU resource/perturbation limit") — the fast chunk
    //       path faults under GPU pressure; and
    //   (b) prefill completes but the first-token logits are all-ZERO → argmax picks
    //       token 0 (EOS) → 0 tokens streamed ("HTTP 200, no tokens streamed").
    // Recovery: retry, and on the retries FORCE per-token prefill — the chunk path is
    // the fault-prone one; per-token is heavier but fault-free, so it completes reliably
    // even on a perturbed GPU (all-zero logits are unambiguous: a legit BOS/token-0 has
    // NON-zero logits, so this never masks a real prediction). See the
    // ds4-cold-first-prefill-fault memory. DS4_PREFILL_ZERO_RETRIES overrides (default 4).
    let max_retries: u32 = std::env::var("DS4_PREFILL_ZERO_RETRIES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4);
    // The retry below FORCES per-token by setting a PROCESS-GLOBAL env var, but the same
    // var is also the OPERATOR's process-scoped config ("DS4_PREFILL_PERTOKEN=1 still forces
    // per-token for any caller that wants the faithful path" — ds4_app_ffi/src/lib.rs).
    // Unconditionally remove_var'ing it on exit conflated the two: an operator who launched
    // with =1 got per-token for request 1, then the cleanup wiped their value and EVERY
    // later request silently auto-routed to chunk — i.e. the faithful path turned itself off
    // after one request, which is exactly the kind of silent unfaithfulness we refuse to
    // report numbers from. Capture the operator's value ONCE and RESTORE it (never bare
    // remove_var), mirroring FuseCapGuard in single_buffer_encoder.rs.
    let operator_pertoken = std::env::var("DS4_PREFILL_PERTOKEN").ok();
    let restore_pertoken = |v: &Option<String>| match v {
        Some(val) => std::env::set_var("DS4_PREFILL_PERTOKEN", val),
        None => std::env::remove_var("DS4_PREFILL_PERTOKEN"),
    };
    let mut session = DecodeSession::new(runner);
    let mut attempt = 0u32;
    loop {
        let err = session.prefill(&prompt).err();
        // NOT just all-zero: `all(|v| v == 0.0)` is FALSE for NaN, so the original
        // guard let the NaN fault mode straight through. See `logits_fault`.
        let logit_fault = err
            .is_none()
            .then(|| logits_fault(session.logits()))
            .flatten();
        if err.is_none() && logit_fault.is_none() {
            break; // healthy prefill
        }
        if attempt >= max_retries {
            restore_pertoken(&operator_pertoken);
            let why = err.map(|e| e.to_string()).unwrap_or_else(|| {
                logit_fault
                    .unwrap_or("degenerate first-token logits")
                    .to_string()
            });
            // Profile the FAILED prefill too. This return is the one case where the numbers
            // matter most — how long did the faulting prefill actually take, over how many
            // retries — and it was silently dropping them. prefill_us isn't computed until
            // after this loop, so take the elapsed directly.
            emit_profile(
                profile,
                "prefill-fault",
                prompt_tokens,
                0,
                tokenize_us,
                t1.elapsed().as_micros(),
                0,
                0,
                0,
            );
            return emit(GenEvent::Error(format!(
                "prefill failed after {attempt} recovery attempts: {why}"
            )));
        }
        attempt += 1;
        let why = err.as_ref().map(|e| e.to_string()).unwrap_or_else(|| {
            logit_fault
                .unwrap_or("degenerate first-token logits")
                .to_string()
        });
        eprintln!(
            "ds4-server: prefill fault ({why}) — retry {attempt}/{max_retries} via per-token"
        );
        // Force the fault-free per-token path for the retry (chunk is what faulted).
        std::env::set_var("DS4_PREFILL_PERTOKEN", "1");
        session = DecodeSession::new(runner);
    }
    restore_pertoken(&operator_pertoken);
    let prefill_us = t1.elapsed().as_micros();
    // Early usage chunk (prompt_tokens known, completion still 0).
    emit(GenEvent::Prefilled { prompt_tokens })?;

    let mut rng = SampleRng::new(req.seed);
    let max_tokens = req.max_tokens as usize;

    // All per-emitted-token streaming state (detok → think-split → tool-scan →
    // emit + stop-sequence detection) lives in one sink so the plain and the
    // DSpark speculative paths handle tokens IDENTICALLY. The sink never advances
    // the decode session — stepping is the caller's job.
    let mut sink = TokenSink {
        detok: StreamingDecoder::new(vocab),
        splitter: ThinkSplitter::new(req.think.enabled()),
        scanner: ToolScanner::new(req.tools.is_some()),
        content_acc: String::new(),
        completion_tokens: 0,
        finish: "length".to_string(),
        eos: st.eos,
        // DS4-Flash: a fresh `<｜User｜>` means the model has moved on to inventing
        // the next turn, so the answer is finished.
        turn_end: vocab.token_id("<｜User｜>"),
        stop: &req.stop,
        emit,
    };

    // ── DSpark speculative decode (default OFF; greedy/argmax ONLY; metal-only) ──
    // Engages iff DS4_DSPARK=1 AND the request is greedy (temperature ≤ 0) AND the
    // CPU drafter loads. The emitted tokens are byte-identical to the plain greedy
    // path by construction (every position still emits + steps the target's argmax;
    // drafts only change how many positions are checked per round). On any failure
    // (env unset, load error, empty tap) it logs once and falls back to the plain
    // path — it NEVER crashes the server.
    #[allow(unused_mut)]
    let mut spec_ran = false;
    #[cfg(feature = "metal")]
    {
        let want_spec =
            std::env::var("DS4_DSPARK").as_deref() == Ok("1") && req.params.temperature <= 0.0;
        if want_spec && dspark_drafter::ensure() {
            let conf_threshold: f32 = std::env::var("DS4_DSPARK_CONF_THRESHOLD")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0.0);
            session.arm_dspark_tap();
            let mut stopped = false; // eos / stop-sequence / client-disconnect-handled
            let mut tap_failed = false; // empty main_hidden tap → fall back to plain
            'spec: while sink.completion_tokens < max_tokens {
                // Anchor: emit the target's greedy token, then step it (the step
                // captures this token's DSpark main_hidden tap).
                if let Some(why) = logits_fault(session.logits()) {
                    session.disarm_dspark_tap();
                    emit_profile(
                        profile,
                        "decode-fault",
                        prompt_tokens,
                        sink.completion_tokens,
                        tokenize_us,
                        prefill_us,
                        t_step,
                        t_sample,
                        t_emit,
                    );
                    return (sink.emit)(GenEvent::Error(format!(
                        "decode fault after {} tokens: {why}",
                        sink.completion_tokens
                    )));
                }
                let ts = Instant::now();
                let a = argmax(session.logits());
                t_sample += ts.elapsed().as_micros();
                let te = Instant::now();
                let stop = sink.handle_token(a)?;
                t_emit += te.elapsed().as_micros();
                if stop {
                    stopped = true;
                    break;
                }
                let tp = Instant::now();
                if let Err(e) = session.step(a) {
                    session.disarm_dspark_tap();
                    {
                        emit_profile(
                            profile,
                            "decode-fault",
                            prompt_tokens,
                            sink.completion_tokens,
                            tokenize_us,
                            prefill_us,
                            t_step,
                            t_sample,
                            t_emit,
                        );
                        return (sink.emit)(GenEvent::Error(format!("decode step: {e}")));
                    }
                }
                t_step += tp.elapsed().as_micros();
                let main_hidden = match session.take_main_hidden() {
                    Some(h) => h,
                    None => {
                        eprintln!(
                            "ds4-dspark: main_hidden tap empty for anchor {a}; \
                             falling back to non-speculative decode for the rest"
                        );
                        tap_failed = true;
                        break;
                    }
                };
                // CPU draft block, trimmed to the confident prefix ℓ∈[1,γ].
                let drafts = dspark_drafter::draft(&main_hidden, a, conf_threshold);
                for dk in drafts {
                    if sink.completion_tokens >= max_tokens {
                        break;
                    }
                    // Verifier argmax at this position: emit + step the TARGET's
                    // choice (this is what keeps the output byte-identical).
                    if let Some(why) = logits_fault(session.logits()) {
                        session.disarm_dspark_tap();
                        emit_profile(
                            profile,
                            "decode-fault",
                            prompt_tokens,
                            sink.completion_tokens,
                            tokenize_us,
                            prefill_us,
                            t_step,
                            t_sample,
                            t_emit,
                        );
                        return (sink.emit)(GenEvent::Error(format!(
                            "decode fault after {} tokens: {why}",
                            sink.completion_tokens
                        )));
                    }
                    let ts = Instant::now();
                    let va = argmax(session.logits());
                    t_sample += ts.elapsed().as_micros();
                    let te = Instant::now();
                    let stop = sink.handle_token(va)?;
                    t_emit += te.elapsed().as_micros();
                    if stop {
                        stopped = true;
                        break 'spec;
                    }
                    let tp = Instant::now();
                    if let Err(e) = session.step(va) {
                        session.disarm_dspark_tap();
                        {
                            emit_profile(
                                profile,
                                "decode-fault",
                                prompt_tokens,
                                sink.completion_tokens,
                                tokenize_us,
                                prefill_us,
                                t_step,
                                t_sample,
                                t_emit,
                            );
                            return (sink.emit)(GenEvent::Error(format!("decode step: {e}")));
                        }
                    }
                    t_step += tp.elapsed().as_micros();
                    if dk != va {
                        break; // first mismatch: `va` was the correction → end the round
                    }
                }
            }
            session.disarm_dspark_tap();
            // The spec path handled the whole generation unless the tap failed
            // mid-stream (then the plain loop below continues from where it left
            // off — the already-emitted tokens stand).
            spec_ran = stopped || !tap_failed;
        }
    }

    // ── Plain path (default; temperature>0; or spec fallback continuation) ──
    // Byte-for-byte identical to the original loop. `while completion < max` is
    // equivalent to the old `for _ in 0..max_tokens` because every non-eos token
    // increments `completion_tokens` exactly once.
    if !spec_ran {
        while sink.completion_tokens < max_tokens {
            if let Some(why) = logits_fault(session.logits()) {
                emit_profile(
                    profile,
                    "decode-fault",
                    prompt_tokens,
                    sink.completion_tokens,
                    tokenize_us,
                    prefill_us,
                    t_step,
                    t_sample,
                    t_emit,
                );
                return (sink.emit)(GenEvent::Error(format!(
                    "decode fault after {} tokens: {why}",
                    sink.completion_tokens
                )));
            }
            let ts = Instant::now();
            let tok = sample(session.logits(), &req.params, &mut rng);
            t_sample += ts.elapsed().as_micros();
            let te = Instant::now();
            let stop = sink.handle_token(tok)?;
            t_emit += te.elapsed().as_micros();
            if stop {
                break;
            }
            let tp = Instant::now();
            if let Err(e) = session.step(tok) {
                {
                    emit_profile(
                        profile,
                        "decode-fault",
                        prompt_tokens,
                        sink.completion_tokens,
                        tokenize_us,
                        prefill_us,
                        t_step,
                        t_sample,
                        t_emit,
                    );
                    return (sink.emit)(GenEvent::Error(format!("decode step: {e}")));
                }
            }
            t_step += tp.elapsed().as_micros();
        }
    }

    let completion_tokens = sink.completion_tokens;
    emit_profile(
        profile,
        "ok",
        prompt_tokens,
        completion_tokens,
        tokenize_us,
        prefill_us,
        t_step,
        t_sample,
        t_emit,
    );

    sink.flush_tail()?;
    sink.resolve_tools()?;

    let finish_reason = sink.finish.clone();
    (sink.emit)(GenEvent::Done {
        finish_reason,
        prompt_tokens,
        completion_tokens,
    })
}

/// DeepSeek-V4.1-Flash generation.
///
/// Same [`TokenSink`] pipeline and same DeepSeek chat template as
/// [`generate_ds`] — V4.1 is a DeepSeek model and its markers are the DeepSeek
/// ones — with a different engine behind it.
///
/// ⚠ **There is no batched prefill here, and that is the model's shape rather
/// than a gap in this function.** V4.1's compressed-KV and indexer caches are
/// built by the same per-position path a decode step takes, so a prompt costs a
/// prompt's worth of steps. On an export whose routed experts are not resident
/// that is seconds per prompt token, which is why this engine is offered rather
/// than defaulted: `engines::default_for` keeps V4.1 on the reference engine
/// until a measured comparison says otherwise.
#[cfg(feature = "metal")]
fn generate_ds41<F>(
    runner: &V41DecodeRunner,
    vocab: &Vocab,
    st: &SpecialTokens,
    req: &GenReq,
    emit: &mut F,
) -> std::io::Result<()>
where
    F: FnMut(GenEvent) -> std::io::Result<()>,
{
    let profile = std::env::var("DS4_SERVER_PROFILE").ok().as_deref() == Some("1");
    let (mut t_sample, mut t_emit, mut t_step) = (0u128, 0u128, 0u128);

    let t0 = Instant::now();
    let msgs: Vec<ChatMessage> = req
        .messages
        .iter()
        .map(|(r, c)| ChatMessage {
            role: r,
            content: c,
        })
        .collect();
    let prompt = vocab.build_chat_prompt(st, &msgs, req.think, req.tools.as_deref());
    observe_prompt_prefix(&prompt);
    let prompt_tokens = prompt.len();
    let tokenize_us = t0.elapsed().as_micros();

    let mut session = match V41DecodeSession::new(runner) {
        Ok(s) => s,
        Err(e) => return emit(GenEvent::Error(format!("deepseek-v4.1 session: {e}"))),
    };
    // Say which read path the weights came in on, with the prompt cost. The
    // direct-read path and the page-fault path differ by several times on a cold
    // read and the slow one is silent, so a reader comparing two runs needs to
    // know which one this was.
    let (armed, spans) = runner.armed_spans();
    if armed != spans {
        eprintln!(
            "ds4-server: DeepSeek-V4.1: {armed} of {spans} weight spans on the direct-read \
             path; the rest are served by page faults, which is correct and slower"
        );
    }
    // A repeated prompt reuses the last prefilled state. `DS4_V41_PREFIX_CACHE=1`
    // turns it on; off is the measured baseline.
    let cache_on = std::env::var("DS4_V41_PREFIX_CACHE").as_deref() == Ok("1");
    // The builder always closes with `[assistant, think_start|think_end]`; the
    // check makes a template change degrade to exact-repeat reuse rather than
    // to a wrong boundary.
    let suffix = if prompt.len() >= 2
        && prompt[prompt.len() - 2] == st.assistant
        && (prompt[prompt.len() - 1] == st.think_start || prompt[prompt.len() - 1] == st.think_end)
    {
        2
    } else {
        0
    };
    let content_len = prompt.len() - suffix;
    let content = prompt[..content_len].to_vec();
    let mut reused = 0usize;
    let mut have_full = false;
    let mut have_content = false;
    if cache_on {
        let hit = V41_PREFIX_CACHE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .and_then(|e| {
                if e.full == prompt {
                    Some((e.full_snap.clone(), true))
                } else if suffix > 0 && content.starts_with(&e.content) {
                    Some((e.content_snap.clone(), false))
                } else {
                    None
                }
            });
        // A miss in memory may still be a hit on disk: `DS4_V41_PREFIX_DISK=<dir>`
        // keeps full-prompt snapshots across server restarts, so a fresh
        // server's first request for a known prompt skips the per-position
        // prefill (seconds per token on a cold page cache, rows 212/213). The
        // directory is per export: a snapshot is only checked against the
        // export's shape, not its weights.
        let hit = hit.or_else(|| {
            let path = v41_disk_snapshot_path(&prompt)?;
            match session.load_snapshot(&path) {
                Ok(s) if s.tokens() == prompt.as_slice() => {
                    eprintln!("ds4-prefix: loaded {} ({} tokens) from disk", path.display(), prompt.len());
                    Some((s, true))
                }
                Ok(_) => None,
                Err(e) => {
                    if path.exists() {
                        eprintln!("ds4-prefix: ignoring {}: {e}", path.display());
                    }
                    None
                }
            }
        });
        if let Some((snap, is_full)) = hit {
            if let Err(err) = session.adopt(&snap) {
                return emit(GenEvent::Error(format!("deepseek-v4.1 prefix reuse: {err}")));
            }
            reused = session.position() as usize;
            have_full = is_full;
            have_content = !is_full;
            if is_full {
                // Seed memory too, so the next exact repeat does not reread the file.
                let mut lock = V41_PREFIX_CACHE.lock().unwrap_or_else(|e| e.into_inner());
                if lock.is_none() {
                    *lock = Some(V41PrefixEntry {
                        full: prompt.clone(),
                        full_snap: snap.clone(),
                        content: Vec::new(),
                        content_snap: snap,
                    });
                }
            }
        }
    }
    let t1 = Instant::now();
    let start = session.position() as usize;
    if start < content_len {
        if let Err(e) = session.prefill(&prompt[start..content_len]) {
            return emit(GenEvent::Error(format!("deepseek-v4.1 prefill: {e}")));
        }
    }
    // Only at the content boundary. A full-snapshot adoption is already past it;
    // snapshotting then would pair this prompt's content tokens with a later
    // position, and the next extension would fail its pos == tokens check.
    let at_content_boundary = session.position() as usize == content_len;
    let content_snap = if cache_on && suffix > 0 && !have_content && at_content_boundary {
        Some(session.snapshot(&content))
    } else {
        None
    };
    let start = session.position() as usize;
    if start < prompt.len() {
        if let Err(e) = session.prefill(&prompt[start..]) {
            return emit(GenEvent::Error(format!("deepseek-v4.1 prefill: {e}")));
        }
    }
    if cache_on {
        let mut lock = V41_PREFIX_CACHE.lock().unwrap_or_else(|e| e.into_inner());
        let full_snap = if have_full {
            lock.as_ref().map(|e| e.full_snap.clone())
        } else {
            let s = session.snapshot(&prompt);
            if let Some(path) = v41_disk_snapshot_path(&prompt) {
                let t = Instant::now();
                match s.save(&path) {
                    Ok(()) => eprintln!(
                        "ds4-prefix: saved {} ({} tokens) in {:.2} s",
                        path.display(),
                        prompt.len(),
                        t.elapsed().as_secs_f64()
                    ),
                    Err(e) => eprintln!("ds4-prefix: could not save {}: {e}", path.display()),
                }
            }
            Some(s)
        };
        match (full_snap, content_snap) {
            (Some(full_snap), Some(content_snap)) => {
                *lock = Some(V41PrefixEntry {
                    full: prompt.clone(),
                    full_snap,
                    content,
                    content_snap,
                });
            }
            (Some(full_snap), None) => {
                // Exact-repeat hit: refresh the full snapshot only.
                if let Some(e) = lock.as_mut() {
                    e.full = prompt.clone();
                    e.full_snap = full_snap;
                }
            }
            _ => {}
        }
    }
    let prefill_us = t1.elapsed().as_micros();
    if let Some(why) = logits_fault(session.logits()) {
        return emit(GenEvent::Error(format!(
            "deepseek-v4.1 prefill fault: {why}"
        )));
    }
    if reused > 0 {
        eprintln!(
            "ds4-prefix: adopted {} of {} tokens (content boundary {}), prefilled {} in {:.2} s",
            reused,
            prompt_tokens,
            content_len,
            prompt_tokens.saturating_sub(reused),
            prefill_us as f64 / 1e6
        );
    }
    emit(GenEvent::Prefilled { prompt_tokens })?;

    let mut rng = SampleRng::new(req.seed);
    let max_tokens = req.max_tokens as usize;
    let mut sink = TokenSink {
        detok: StreamingDecoder::new(vocab),
        splitter: ThinkSplitter::new(req.think.enabled()),
        scanner: ToolScanner::new(req.tools.is_some()),
        content_acc: String::new(),
        completion_tokens: 0,
        finish: "length".to_string(),
        eos: st.eos,
        turn_end: -1,
        stop: &req.stop,
        emit,
    };
    // `DS4_V41_INTERLEAVE_AB` -- see the block inside the loop. Declared here
    // so the summary can print after the turn ends.
    let interleave_ab: Option<String> = std::env::var("DS4_V41_INTERLEAVE_AB")
        .ok()
        .filter(|v| !v.is_empty() && v != "0");
    let mut interleave_steps: Vec<(bool, f64)> = Vec::new();
    while sink.completion_tokens < max_tokens {
        if let Some(why) = logits_fault(session.logits()) {
            return (sink.emit)(GenEvent::Error(format!(
                "deepseek-v4.1 decode fault after {} tokens: {why}",
                sink.completion_tokens
            )));
        }
        let ts = Instant::now();
        let tok = sample(session.logits(), &req.params, &mut rng);
        t_sample += ts.elapsed().as_micros();
        if tok == st.eos {
            sink.finish = "stop".to_string();
            break;
        }
        let ts = Instant::now();
        if sink.handle_token(tok)? {
            break;
        }
        t_emit += ts.elapsed().as_micros();
        let ts = Instant::now();
        if let Err(e) = session.step(tok) {
            return (sink.emit)(GenEvent::Error(format!("deepseek-v4.1 decode step: {e}")));
        }
        let step_us = ts.elapsed().as_micros();
        t_step += step_us;
        // `DS4_V41_INTERLEAVE_AB=<substring>` prices ONE kernel on the served
        // path by alternating arms per decode step inside a single process.
        //
        // Rounds 65.6 and 65.7 priced `routed_moe` and then tried to price
        // `attn_out_chain` with separate arm processes. Only the first gave a
        // number (+1.46 ms) and it could not be reproduced; round 66.0 showed
        // why -- the host's within-run step time moves by up to 39%, so arms
        // minutes apart measure the machine, not the kernel. Alternating arms
        // every step puts both treatments under the SAME drift trajectory, so
        // the paired difference cancels it.
        //
        // Even-indexed tokens run the control arm, odd-indexed the treated arm.
        // The pattern is applied for the FOLLOWING step, and every step is
        // tagged with the arm that produced it. Prints per-arm medians and the
        // paired difference at the end of the turn.
        if interleave_ab.is_some() {
            let doubled = sink.completion_tokens % 2 == 1;
            let want = if doubled {
                interleave_ab.clone()
            } else {
                None
            };
            runner.bridge().set_double_pattern(want);
            interleave_steps.push((doubled, step_us as f64 / 1e3));
        }
        if std::env::var("DS4_V41_CB_CENSUS").as_deref() == Ok("1") {
            eprintln!(
                "{}",
                runner
                    .bridge()
                    .census_summary(&format!("tok{}", sink.completion_tokens), step_us as f64 / 1e3)
            );
        }
        // `DS4_V41_KERNEL_GEOM=1` adds the per-kernel geometry ranking on the
        // SERVED path. The count alone cannot rank the work: `bf16_linear` is
        // 26% of dispatches and worth under 2 ms, while the MoE is a third of
        // the dispatches and most of the time. The step test that prints this
        // needs an IQ1_S reference fixture this machine does not have, so a
        // campaign round cannot otherwise see it; here it costs one gated
        // eprintln behind the knob that already turns the census on.
        //
        // `tg/disp` is how much of the machine one dispatch asks for. It is a
        // real signal but NOT a price: this dump carries no per-kernel time,
        // whereas `ds4-census` does. Round 66.9 read those prices off the
        // served path as a 385-row steady-state aggregate: `routed_moe` 31.7 ms
        // GPU / 54.6 ms wall / 440 disp, `attn_out_chain` 29.2 ms GPU / 64.4 ms
        // wall / 1156 disp, `attn_project` 16.9 ms GPU / 37.1 ms wall / 760 disp
        // -- the top three are 77.8 ms, 93.8% of a flat 82.9 ms GPU busy. The
        // dispatch counts are WORKLOAD, not cost: `attn_out_chain` issues 1156
        // dispatches for 29.2 ms while `routed_moe` issues 440 for 31.7 ms, so
        // ranking by dispatch count ranks the wrong family first. (The earlier
        // 31.4 / 32.2 / 16.1 ms and 560 / 1399 / 761 disp figures came from a
        // 9-row cold census; the 73.1 / 66.6 ms figures before those were
        // test-path readings, ~2.2x the served cost. Both are superseded, not
        // rewritten.) Note also that this dump's top-6-by-GPU cut cannot show a
        // host site: a host charge has no GPU time by construction. Round 66.9
        // fixed that in `census_summary`; the host sites turn out to be 4-8% of
        // the step, so the step is dominated by GPU plus serialize cost, not by
        // host memcpy. Round 58 ranked by `tg/disp` alone and named
        // the rms_norm family first; round 59 measured that lever at ~7.9 ms of
        // a 197.5 ms step, i.e. 5.27 tok/s best case against a 24.8 target.
        // Price a candidate in ms before acting on this ranking.
        if std::env::var("DS4_V41_KERNEL_GEOM").as_deref() == Ok("1") {
            let (geom, total, conflicts) = runner.bridge().kernel_geometry();
            eprintln!(
                "ds4-geom tok{}: {} dispatches attributed, {conflicts} conflicts{}",
                sink.completion_tokens,
                total,
                if conflicts == 0 {
                    ""
                } else {
                    "  <-- the ranking below is NOT usable"
                }
            );
            // The older `take(24)` hid the untruncated tail: round 65.9 found a
            // ~24-dispatch per-token alternation that survives after removing
            // the only printed varying kernel, and the MoE / `mul_mv_id` / `sum6`
            // family is the leading candidate for it. `DS4_V41_KERNEL_GEOM_N`
            // widens the dump so that tail is inspectable. It changes only how
            // many rows are printed, never the ranking or the served output.
            let take_n: usize = std::env::var("DS4_V41_KERNEL_GEOM_N")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(24);
            let shown = geom.iter().take(take_n).count();
            if geom.len() > shown {
                eprintln!(
                    "ds4-geom tok{}:   ... {} more kernel families not shown (set DS4_V41_KERNEL_GEOM_N to widen)",
                    sink.completion_tokens,
                    geom.len() - shown
                );
            }
            for (name, n, tg, th) in geom.iter().take(take_n) {
                eprintln!(
                    "ds4-geom tok{}:   {name:<46} {n:5} disp ({:4.1}%)  {:8.1} tg/disp  {:4} thr/tg  {:9} threads",
                    sink.completion_tokens,
                    *n as f64 * 100.0 / total.max(1) as f64,
                    *tg as f64 / (*n).max(1) as f64,
                    if *tg > 0 { th / tg } else { 0 },
                    th,
                );
            }
        }
    }
    if let Some(pat) = interleave_ab {
        // Paired at the token level: the odd/even split is exact by
        // construction because the arm is chosen from the token index, so the
        // two arms see the same number of steps to within one.
        let mut ctrl: Vec<f64> = Vec::new();
        let mut treat: Vec<f64> = Vec::new();
        for (doubled, ms) in &interleave_steps {
            if *doubled {
                treat.push(*ms);
            } else {
                ctrl.push(*ms);
            }
        }
        let median = |v: &mut Vec<f64>| -> f64 {
            if v.is_empty() {
                return f64::NAN;
            }
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            v[v.len() / 2]
        };
        // Did the arm actually bind? The selector is a substring match against
        // REGISTERED pipeline keys, and a selector that matches nothing is a
        // silent no-op: every step runs the control path, so the delta is ~0.00
        // ms and looks exactly like a real null result. An unbound arm that
        // reports "no effect" is the most expensive kind of wrong answer -- it
        // retires a lever that was never tested. Say so before the number.
        // `double_bound()` and not `double_pattern().is_some()`: the setter
        // stores the pattern even when nothing matched.
        let bound = runner.bridge().double_bound();
        if !bound {
            eprintln!(
                "ds4-interleave [{pat}]: ARM DID NOT BIND -- no registered pipeline \
                 key contains this substring, so every step ran the control path. \
                 The delta below is meaningless and must NOT be recorded as a \
                 null result. Check the name against the GEOM dump."
            );
        }
        let (cm, tm) = (median(&mut ctrl), median(&mut treat));
        eprintln!(
            "ds4-interleave [{pat}]: bound={bound} control n={} median {cm:.2} ms | doubled n={} median {tm:.2} ms | paired delta {:+.2} ms",
            ctrl.len(),
            treat.len(),
            tm - cm
        );
        if bound {
            eprintln!(
                "ds4-interleave [{pat}]: ctrl min {:.2} max {:.2} | treat min {:.2} max {:.2} (spread is the drift this cancels)",
                ctrl.iter().cloned().fold(f64::INFINITY, f64::min),
                ctrl.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
                treat.iter().cloned().fold(f64::INFINITY, f64::min),
                treat.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
            );
        }
    }
    sink.flush_tail()?;
    sink.resolve_tools()?;
    let finish_reason = sink.finish.clone();
    let completion_tokens = sink.completion_tokens;
    emit_profile(
        profile,
        "ok",
        prompt_tokens,
        completion_tokens,
        tokenize_us,
        prefill_us,
        t_step,
        t_sample,
        t_emit,
    );
    (sink.emit)(GenEvent::Done {
        finish_reason,
        prompt_tokens,
        completion_tokens,
    })
}

/// GLM-5.2 generation loop (plain greedy/sampled; no DSpark). Uses the same
/// [`TokenSink`] streaming pipeline as the DeepSeek path so detok / think-split /
/// tool-scan / stop-sequence behaviour is identical; only the decode engine
/// differs (GLM MLA + DSA + GlmMoeDsa via `GlmDecodeSession`).
#[cfg(feature = "metal")]
fn generate_glm<F>(
    runner: &GlmDecodeRunner,
    vocab: &Vocab,
    st: &SpecialTokens,
    req: &GenReq,
    emit: &mut F,
) -> std::io::Result<()>
where
    F: FnMut(GenEvent) -> std::io::Result<()>,
{
    let msgs: Vec<ChatMessage> = req
        .messages
        .iter()
        .map(|(r, c)| ChatMessage {
            role: r,
            content: c,
        })
        .collect();
    let prompt = vocab.build_chat_prompt_glm(st, &msgs);
    observe_prompt_prefix(&prompt);
    let prompt_tokens = prompt.len();

    // Silent-cb-fault recovery. 35e6adde5/b38de50bf added this to the DeepSeek path and left
    // GLM and Qwen in the pre-fix shape — the guard landed on ONE of three siblings. A faulted
    // Metal cb completes with status != Error but ALL-ZERO logits, so argmax picks token 0
    // (EOS) and the client gets "HTTP 200, no tokens streamed" with no error anywhere. A legit
    // BOS/token-0 has NON-zero logits, so all-zero is unambiguous and never masks a real
    // prediction. Qwen2 is the Starter model that ships on every Mac, so this shipped as a
    // silent zero-token 200. Retry (a transient fault usually clears); then fail LOUDLY.
    let max_retries: u32 = std::env::var("DS4_PREFILL_ZERO_RETRIES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4);
    let mut session = GlmDecodeSession::new(runner);
    let mut attempt = 0u32;
    loop {
        let err = session.prefill(&prompt).err();
        // NOT just all-zero: `all(|v| v == 0.0)` is FALSE for NaN, so the original
        // guard let the NaN fault mode straight through. See `logits_fault`.
        let logit_fault = err
            .is_none()
            .then(|| logits_fault(session.logits()))
            .flatten();
        if err.is_none() && logit_fault.is_none() {
            break;
        }
        let why = err
            .as_ref()
            .map(|e| e.to_string())
            .unwrap_or_else(|| "all-zero first-token logits (silent GPU cb fault)".to_string());
        if attempt >= max_retries {
            return emit(GenEvent::Error(format!(
                "prefill failed after {attempt} recovery attempts: {why}"
            )));
        }
        attempt += 1;
        eprintln!("ds4-server: prefill fault ({why}) — retry {attempt}/{max_retries}");
        session = GlmDecodeSession::new(runner);
    }
    emit(GenEvent::Prefilled { prompt_tokens })?;

    let mut rng = SampleRng::new(req.seed);
    let max_tokens = req.max_tokens as usize;
    let mut sink = TokenSink {
        detok: StreamingDecoder::new(vocab),
        splitter: ThinkSplitter::new(req.think.enabled()),
        scanner: ToolScanner::new(req.tools.is_some()),
        content_acc: String::new(),
        completion_tokens: 0,
        finish: "length".to_string(),
        eos: st.eos,
        turn_end: -1,
        stop: &req.stop,
        emit,
    };

    // GLM ends the assistant turn with <|user|> / <|observation|> / <|endoftext|>
    // (TokenSink only knows the single `eos`), so stop on any of them BEFORE the
    // marker reaches the detokenizer (else it streams as literal "<|user|>" text).
    let glm_stops: Vec<i32> = [
        st.eos,
        vocab.token_id("<|user|>"),
        vocab.token_id("<|observation|>"),
        vocab.token_id("<|endoftext|>"),
    ]
    .into_iter()
    .filter(|&id| id >= 0)
    .collect();

    while sink.completion_tokens < max_tokens {
        if let Some(why) = logits_fault(session.logits()) {
            return (sink.emit)(GenEvent::Error(format!(
                "decode fault after {} tokens: {why}",
                sink.completion_tokens
            )));
        }
        let tok = sample(session.logits(), &req.params, &mut rng);
        if glm_stops.contains(&tok) {
            sink.finish = "stop".to_string();
            break;
        }
        if sink.handle_token(tok)? {
            break;
        }
        if let Err(e) = session.step(tok) {
            return (sink.emit)(GenEvent::Error(format!("decode step: {e}")));
        }
    }

    sink.flush_tail()?;
    sink.resolve_tools()?;
    let finish_reason = sink.finish.clone();
    let completion_tokens = sink.completion_tokens;
    (sink.emit)(GenEvent::Done {
        finish_reason,
        prompt_tokens,
        completion_tokens,
    })
}

/// Laguna S 2.1 generation loop — same streaming pipeline as GLM; only the decode
/// engine differs (`LagunaDecodeSession`: GQA + routed Q2_K/Q3_K MoE + Q8_0). Reuses
/// the GLM chat template + stop markers as a first pass (WIP: laguna-specific
/// template TBD).
#[cfg(feature = "metal")]
fn generate_laguna<F>(
    runner: &LagunaDecodeRunner,
    vocab: &Vocab,
    st: &SpecialTokens,
    req: &GenReq,
    emit: &mut F,
) -> std::io::Result<()>
where
    F: FnMut(GenEvent) -> std::io::Result<()>,
{
    let msgs: Vec<ChatMessage> = req
        .messages
        .iter()
        .map(|(r, c)| ChatMessage {
            role: r,
            content: c,
        })
        .collect();
    // Laguna template, not GLM — the sibling of the specials mis-dispatch fixed in
    // lib.rs. A wrong template here would NOT crash: it would silently prompt the
    // model in a format it was never trained on, which is worse than the crash.
    let prompt = vocab.build_chat_prompt_laguna(st, &msgs, req.think);
    observe_prompt_prefix(&prompt);
    let prompt_tokens = prompt.len();

    let mut session = LagunaDecodeSession::new(runner);
    if let Err(e) = session.prefill(&prompt) {
        return emit(GenEvent::Error(format!("laguna prefill: {e}")));
    }
    if let Some(why) = logits_fault(session.logits()) {
        return emit(GenEvent::Error(format!("laguna prefill fault: {why}")));
    }
    emit(GenEvent::Prefilled { prompt_tokens })?;

    let mut rng = SampleRng::new(req.seed);
    let max_tokens = req.max_tokens as usize;
    let mut sink = TokenSink {
        detok: StreamingDecoder::new(vocab),
        splitter: ThinkSplitter::new(req.think.enabled()),
        scanner: ToolScanner::new(req.tools.is_some()),
        content_acc: String::new(),
        completion_tokens: 0,
        finish: "length".to_string(),
        eos: st.eos,
        turn_end: -1,
        stop: &req.stop,
        emit,
    };
    // A Laguna assistant turn CLOSES WITH `</assistant>` (see
    // Vocab::build_chat_prompt_laguna, which emits exactly that) -- not with any
    // of GLM's markers. This list was GLM's, carried over unconverted along with
    // the tokenizer and chat-template dispatch, and `<|user|>` /
    // `<|observation|>` simply do not exist in the Laguna vocab, so they were
    // filtered out by the `id >= 0` guard and the ONLY live stop was EOS. The
    // model duly ended its turn with `</assistant>`, nothing matched, and
    // generation ran on -- emitting the literal tag and then starting a fresh
    // answer, to max_tokens.
    let stops: Vec<i32> = [
        st.eos,
        vocab.token_id("</assistant>"),
        vocab.token_id("<|endoftext|>"),
    ]
    .into_iter()
    .filter(|&id| id >= 0)
    .collect();
    debug_assert!(
        stops.len() >= 2,
        "laguna needs both EOS and </assistant> as stops; got {stops:?}"
    );

    while sink.completion_tokens < max_tokens {
        if let Some(why) = logits_fault(session.logits()) {
            return (sink.emit)(GenEvent::Error(format!(
                "laguna decode fault after {} tokens: {why}",
                sink.completion_tokens
            )));
        }
        let tok = sample(session.logits(), &req.params, &mut rng);
        if stops.contains(&tok) {
            sink.finish = "stop".to_string();
            break;
        }
        if sink.handle_token(tok)? {
            break;
        }
        if let Err(e) = session.step(tok) {
            return (sink.emit)(GenEvent::Error(format!("laguna decode step: {e}")));
        }
    }
    sink.flush_tail()?;
    sink.resolve_tools()?;
    let finish_reason = sink.finish.clone();
    let completion_tokens = sink.completion_tokens;
    (sink.emit)(GenEvent::Done {
        finish_reason,
        prompt_tokens,
        completion_tokens,
    })
}

/// Qwen2 dense generation loop (plain greedy/sampled; no DSpark). Uses the same
/// [`TokenSink`] streaming pipeline as the DeepSeek/GLM paths so detok /
/// think-split / tool-scan / stop-sequence behaviour is identical; only the
/// decode engine differs (dense Qwen2 via `QwenDecodeSession`). The prompt uses
/// the DeepSeek-R1-Distill template (R1-Distill markers, not Qwen `<|im_start|>`).
#[cfg(feature = "metal")]
fn generate_qwen<F>(
    runner: &QwenDecodeRunner,
    vocab: &Vocab,
    st: &SpecialTokens,
    req: &GenReq,
    emit: &mut F,
) -> std::io::Result<()>
where
    F: FnMut(GenEvent) -> std::io::Result<()>,
{
    let msgs: Vec<ChatMessage> = req
        .messages
        .iter()
        .map(|(r, c)| ChatMessage {
            role: r,
            content: c,
        })
        .collect();
    let prompt = vocab.build_chat_prompt_qwen(st, &msgs, req.think, req.tools.as_deref());
    observe_prompt_prefix(&prompt);
    let prompt_tokens = prompt.len();

    // Silent-cb-fault recovery. 35e6adde5/b38de50bf added this to the DeepSeek path and left
    // GLM and Qwen in the pre-fix shape — the guard landed on ONE of three siblings. A faulted
    // Metal cb completes with status != Error but ALL-ZERO logits, so argmax picks token 0
    // (EOS) and the client gets "HTTP 200, no tokens streamed" with no error anywhere. A legit
    // BOS/token-0 has NON-zero logits, so all-zero is unambiguous and never masks a real
    // prediction. Qwen2 is the Starter model that ships on every Mac, so this shipped as a
    // silent zero-token 200. Retry (a transient fault usually clears); then fail LOUDLY.
    let max_retries: u32 = std::env::var("DS4_PREFILL_ZERO_RETRIES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4);
    let mut session = QwenDecodeSession::new(runner);
    let mut attempt = 0u32;
    loop {
        let err = session.prefill(&prompt).err();
        // NOT just all-zero: `all(|v| v == 0.0)` is FALSE for NaN, so the original
        // guard let the NaN fault mode straight through. See `logits_fault`.
        let logit_fault = err
            .is_none()
            .then(|| logits_fault(session.logits()))
            .flatten();
        if err.is_none() && logit_fault.is_none() {
            break;
        }
        let why = err
            .as_ref()
            .map(|e| e.to_string())
            .unwrap_or_else(|| "all-zero first-token logits (silent GPU cb fault)".to_string());
        if attempt >= max_retries {
            return emit(GenEvent::Error(format!(
                "prefill failed after {attempt} recovery attempts: {why}"
            )));
        }
        attempt += 1;
        eprintln!("ds4-server: prefill fault ({why}) — retry {attempt}/{max_retries}");
        session = QwenDecodeSession::new(runner);
    }
    emit(GenEvent::Prefilled { prompt_tokens })?;

    // Coherence harness (DS4_QWEN_LOGIT_DUMP=<path>:<nsteps>): dump the raw f32 logits
    // after prefill (step0 = lm-head q4_k matvec) and after each of `nsteps` GREEDY
    // (argmax) decode steps (per-layer q4_k matvecs), then exit. Deterministic within a
    // run, so two processes (e.g. DS4_Q4K_WIDE=0 vs =1) can be compared logit-for-logit
    // (argmax match + max|Δ|) against the baseline's own run-to-run noise floor.
    if let Ok(spec) = std::env::var("DS4_QWEN_LOGIT_DUMP") {
        let (path, nsteps) = spec
            .rsplit_once(':')
            .map(|(p, n)| (p.to_string(), n.parse::<usize>().unwrap_or(0)))
            .unwrap_or((spec.clone(), 0));
        let argmax = |v: &[f32]| {
            v.iter()
                .enumerate()
                .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &x)| {
                    if x > bv {
                        (i, x)
                    } else {
                        (bi, bv)
                    }
                })
                .0
        };
        let dump = |step: usize, v: &[f32]| {
            let mut bytes = Vec::with_capacity(v.len() * 4);
            for &x in v {
                bytes.extend_from_slice(&x.to_le_bytes());
            }
            let _ = std::fs::write(format!("{path}.step{step}"), &bytes);
            eprintln!("[logit-dump] step{step} argmax={} n={}", argmax(v), v.len());
        };
        dump(0, session.logits());
        let mut tok = argmax(session.logits()) as i32;
        for s in 1..=nsteps {
            session
                .step(tok)
                .map_err(|e| std::io::Error::other(e.to_string()))?;
            dump(s, session.logits());
            tok = argmax(session.logits()) as i32;
        }
        return emit(GenEvent::Done {
            finish_reason: "stop".into(),
            prompt_tokens,
            completion_tokens: nsteps,
        });
    }

    let mut rng = SampleRng::new(req.seed);
    let max_tokens = req.max_tokens as usize;
    let mut sink = TokenSink {
        detok: StreamingDecoder::new(vocab),
        splitter: ThinkSplitter::new(req.think.enabled()),
        scanner: ToolScanner::new(req.tools.is_some()),
        content_acc: String::new(),
        completion_tokens: 0,
        finish: "length".to_string(),
        eos: st.eos,
        turn_end: -1,
        stop: &req.stop,
        emit,
    };

    // R1-Distill ends the assistant turn with <｜end▁of▁sentence｜> (== st.eos,
    // already handled by TokenSink) or the next <｜User｜> marker; stop on the
    // user marker too so it never streams as literal text.
    let qwen_stops: Vec<i32> = [st.eos, st.user]
        .into_iter()
        .filter(|&id| id >= 0)
        .collect();

    while sink.completion_tokens < max_tokens {
        if let Some(why) = logits_fault(session.logits()) {
            return (sink.emit)(GenEvent::Error(format!(
                "decode fault after {} tokens: {why}",
                sink.completion_tokens
            )));
        }
        let tok = sample(session.logits(), &req.params, &mut rng);
        if qwen_stops.contains(&tok) {
            sink.finish = "stop".to_string();
            break;
        }
        if sink.handle_token(tok)? {
            break;
        }
        if let Err(e) = session.step(tok) {
            return (sink.emit)(GenEvent::Error(format!("decode step: {e}")));
        }
    }

    sink.flush_tail()?;
    sink.resolve_tools()?;
    let finish_reason = sink.finish.clone();
    let completion_tokens = sink.completion_tokens;
    (sink.emit)(GenEvent::Done {
        finish_reason,
        prompt_tokens,
        completion_tokens,
    })
}


/// Inkling-2 (`inkling2`) through the one-token-at-a-time Metal session.
///
/// The prompt is the model's own frame (`<|message_ROLE|><|content_text|>` +
/// text + `<|end_message|>`, no BOS, no generation prefix - the model opens its
/// own turn), so the loop is the Qwen loop with that prompt builder and the
/// model's turn markers as stops. The session's decode kernel is written for a
/// bounded window; a prompt that leaves no room for the request is diagnosed
/// here with both numbers rather than discovered as an opaque step failure.
#[cfg(feature = "metal")]
fn generate_inkling2<F>(
    runner: &Inkling2DecodeRunner,
    vocab: &Vocab,
    st: &SpecialTokens,
    req: &GenReq,
    emit: &mut F,
) -> std::io::Result<()>
where
    F: FnMut(GenEvent) -> std::io::Result<()>,
{
    let msgs: Vec<ChatMessage> = req
        .messages
        .iter()
        .map(|(r, c)| ChatMessage {
            role: r,
            content: c,
        })
        .collect();
    let t0 = Instant::now();
    let prompt = vocab.build_chat_prompt_inkling2(st, &msgs, req.tools.as_deref());
    observe_prompt_prefix(&prompt);
    let prompt_tokens = prompt.len();
    let tokenize_us = t0.elapsed().as_micros();
    let profile = std::env::var("DS4_SERVER_PROFILE").ok().as_deref() == Some("1");
    let (mut t_step, mut t_sample, mut t_emit) = (0u128, 0u128, 0u128);

    let max_pos = runner.max_pos;
    let need = prompt_tokens.saturating_add(req.max_tokens as usize);
    if need > max_pos {
        return emit(GenEvent::Error(format!(
            "prompt is {prompt_tokens} tokens and the request asks for {} more, beyond this \
             engine's {max_pos}-position decode capacity",
            req.max_tokens
        )));
    }

    let t1 = Instant::now();
    let mut session = Inkling2DecodeSession::new(runner);
    let max_retries: u32 = 4;
    let mut attempt = 0u32;
    loop {
        let err = session.prefill(&prompt).err();
        let logit_fault = err
            .is_none()
            .then(|| logits_fault(session.logits()))
            .flatten();
        if err.is_none() && logit_fault.is_none() {
            break;
        }
        let why = err
            .as_ref()
            .map(|e| e.to_string())
            .unwrap_or_else(|| "all-zero first-token logits (silent GPU cb fault)".to_string());
        if attempt >= max_retries {
            emit_profile(profile, "prefill_failed", prompt_tokens, 0, tokenize_us, t1.elapsed().as_micros(), 0, 0, 0);
            return emit(GenEvent::Error(format!(
                "prefill failed after {attempt} recovery attempts: {why}"
            )));
        }
        attempt += 1;
        eprintln!("ds4-server: inkling2 prefill fault ({why}) - retry {attempt}/{max_retries}");
        session = Inkling2DecodeSession::new(runner);
    }
    let prefill_us = t1.elapsed().as_micros();
    // Round 44: `decode` scopes the per-kernel table to this request's decode by
    // clearing it here, after the prefill's rows have been accumulated.
    let site_mode = std::env::var("INKLING_SITE_STATS").unwrap_or_default();
    if site_mode == "decode" {
        session.reset_runner_sites();
    }
    // Round 69: the host phase table is likewise this request's decode only.
    session.reset_host_phases();
    if std::env::var("INKLING_EXPERT_STATS").is_ok() {
        let (h, m) = session.expert_stats();
        eprintln!(
            "ds4-server: inkling2 expert cache: {h} hits, {m} misses ({:.1}% hit) over {} draws; layer-major prefill reads {} expert slices, {:.1} GB bound",
            if h + m > 0 { 100.0 * h as f64 / (h + m) as f64 } else { 0.0 },
            h + m,
            session.prefill_reads(),
            session.prefill_bind_bytes() as f64 / 1e9
        );
        let (n, secs) = session.runner_dispatch_stats();
        eprintln!(
            "ds4-server: inkling2 prefill dispatch: {n} dispatches, {secs:.1} s of command-buffer wait (prefill was {:.1} s)",
            prefill_us as f64 / 1e6
        );
    }
    emit(GenEvent::Prefilled { prompt_tokens })?;

    // Decode-side counters, captured before the loop so the block below reports
    // the decode's own numbers; the prefill's were printed just above.
    let (dh0, dm0) = session.expert_stats();
    let (dc0, ds0) = session.runner_dispatch_stats();
    let dk0 = session.runner_kernel_count();
    // Round 68: the host counters and the round-68 instrument counters are
    // LIFETIME totals on the runner, while `cmds`, `kernels` and the wait are
    // per request. Printing them side by side without offsetting cost this
    // campaign an hour of arithmetic that over-accounted a token's budget by
    // 50 s, because the activation seconds carried the prefill's. Offset them
    // here, so the decode line is one scope throughout.
    let (_, _, dwu0, dau0, dac0, drd0, drc0) = session.host_stats();
    let (dcr0, dcf0, dca0, _) = session.runner_cb_fault_stats();
    let da0 = session.expert_prefetch_calls();
    let de0 = session.expert_evictions();

    let mut rng = SampleRng::new(req.seed);
    let max_tokens = req.max_tokens as usize;
    let mut sink = TokenSink {
        detok: StreamingDecoder::new(vocab),
        splitter: ThinkSplitter::new(req.think.enabled()),
        scanner: ToolScanner::new(req.tools.is_some()),
        content_acc: String::new(),
        completion_tokens: 0,
        finish: "length".to_string(),
        eos: st.eos,
        turn_end: st.think_end,
        stop: &req.stop,
        emit,
    };

    // Round 39: every per-token step, so the decode line can report the shape of
    // the distribution (min / p50 / max) instead of only its mean. Round 38's
    // three runs averaged 8.42 / 3.15 / 1.80 s at the same configuration, and a
    // mean cannot say whether that is a stable level or a bimodal machine.
    let mut step_us_samples: Vec<u128> = Vec::new();

    let inkling_stops: Vec<i32> = [st.eos, st.think_end]
        .into_iter()
        .filter(|&id| id >= 0)
        .collect();

    while sink.completion_tokens < max_tokens {
        if let Some(why) = logits_fault(session.logits()) {
            emit_profile(profile, "decode_fault", prompt_tokens, sink.completion_tokens, tokenize_us, prefill_us, t_step, t_sample, t_emit);
            return (sink.emit)(GenEvent::Error(format!(
                "decode fault after {} tokens: {why}",
                sink.completion_tokens
            )));
        }
        let ts = Instant::now();
        let tok = sample(session.logits(), &req.params, &mut rng);
        t_sample += ts.elapsed().as_micros();
        if inkling_stops.contains(&tok) {
            sink.finish = "stop".to_string();
            break;
        }
        let te = Instant::now();
        let done = sink.handle_token(tok)?;
        t_emit += te.elapsed().as_micros();
        if done {
            break;
        }
        let td = Instant::now();
        if let Err(e) = session.step(tok) {
            emit_profile(profile, "decode_fault", prompt_tokens, sink.completion_tokens, tokenize_us, prefill_us, t_step, t_sample, t_emit);
            return (sink.emit)(GenEvent::Error(format!("decode step: {e}")));
        }
        let step_us = td.elapsed().as_micros();
        t_step += step_us;
        step_us_samples.push(step_us);
    }

    if std::env::var("INKLING_EXPERT_STATS").is_ok() {
        let (h, m) = session.expert_stats();
        let (cmds, secs) = session.runner_dispatch_stats();
        let kernels = session.runner_kernel_count();
        // Round 68: the status-read count is the fault counter's positive
        // control - zero faults over zero reads says nothing.
        let (cb_reads, cb_faults, cb_allocs, cb_first) = session.runner_cb_fault_stats();
        let (cb_reads, cb_faults, cb_allocs) =
            (cb_reads - dcr0, cb_faults - dcf0, cb_allocs - dca0);
        let draws = (h + m - dh0 - dm0).max(1);
        let (rs, rr) = session.expert_residency();
        let advises = session.expert_prefetch_calls();
        let evictions = session.expert_evictions();
        let (pin_bytes, pin_budget) = session.expert_pin_stats();
        // Round 58: the tier's OWN residency, as opposed to the model-file pages
        // sampled before the cache lookup.
        let (wire_bytes, wire_budget, wire_fails, ws, wr, ls, lr) = session.expert_tier_residency();
        // Round 60: where the host side of a token actually goes.
        let (wh, wm, wu, au, ac, rd, rc) = session.host_stats();
        let (wu, au, ac, rd, rc) = (wu - dwu0, au - dau0, ac - dac0, rd - drd0, rc - drc0);
        // Round 61: how much of the tier the prefill filled and how much the
        // decode had to reclaim.
        let (pb, pbud, tb, tev) = session.tier_admission();
        let mut sorted = step_us_samples.clone();
        sorted.sort_unstable();
        let (smin, sp50, smax) = if sorted.is_empty() {
            (0, 0, 0)
        } else {
            (sorted[0], sorted[sorted.len() / 2], sorted[sorted.len() - 1])
        };
        eprintln!(
            "ds4-server: inkling2 decode: {} cmd buffers, {} kernels, {} status reads, {} command-buffer fault(s), {} refused allocation(s){}, {:.1} s command-buffer wait over {} tokens ({:.2} s decode wall, this request); expert cache {} hits, {} misses ({:.1}% hit) over {} draws, {:.1} GB cached, OS-resident {:.1}% of {} sampled slice pages, {} slice reads asked for, {} evictions, {:.1} of {:.1} GB pinned; prefill-pinned {:.1} of {:.1} GB, tier {:.1} GB, {} tier evictions; host weight uploads {:.3} s ({} hits / {} misses), activations {:.3} s over {} calls, readback {:.3} s over {} calls; tier {:.1} of {:.1} GB wired ({} mlock failures), tier pages OS-resident {:.1}% of {} wired and {:.1}% of {} unwired; per-token step min {} p50 {} max {} ms",
            cmds - dc0,
            kernels - dk0,
            cb_reads,
            cb_faults,
            cb_allocs,
            cb_first
                .map(|s| format!(" [first {s}]"))
                .unwrap_or_default(),
            secs - ds0,
            sink.completion_tokens,
            t_step as f64 / 1e6,
            h - dh0,
            m - dm0,
            100.0 * (h - dh0) as f64 / draws as f64,
            draws,
            session.expert_cached_bytes() as f64 / 1e9,
            if rs > 0 { 100.0 * rr as f64 / rs as f64 } else { 0.0 },
            rs,
            advises - da0,
            evictions - de0,
            pin_bytes as f64 / 1e9,
            pin_budget as f64 / 1e9,
            pb as f64 / 1e9,
            pbud as f64 / 1e9,
            tb as f64 / 1e9,
            tev,
            wu,
            wh,
            wm,
            au,
            ac,
            rd,
            rc,
            wire_bytes as f64 / 1e9,
            wire_budget as f64 / 1e9,
            wire_fails,
            if ws > 0 { 100.0 * wr as f64 / ws as f64 } else { 0.0 },
            ws,
            if ls > 0 { 100.0 * lr as f64 / ls as f64 } else { 0.0 },
            ls,
            smin / 1000,
            sp50 / 1000,
            smax / 1000
        );
    }

    // Round 69: per-phase host table for this request's decode, sorted by host
    // residual, with the sums that must reconcile against the decode line.
    if session.host_phases_enabled() {
        let ntok = sink.completion_tokens.max(1) as f64;
        let mut rows = session.host_phases();
        let sum_wall: f64 = rows.iter().map(|r| r.wall_s).sum();
        let sum_wait: f64 = rows.iter().map(|r| r.wait_s).sum();
        let sum_act: f64 = rows.iter().map(|r| r.act_s).sum();
        let sum_read: f64 = rows.iter().map(|r| r.read_s).sum();
        let sum_wup: f64 = rows.iter().map(|r| r.wup_s).sum();
        let sum_rest: f64 = rows.iter().map(|r| r.rest_s()).sum();
        eprintln!(
            "ds4-server: inkling2 host phases ({} tokens, sum wall {:.3} s = {:.2} ms/token, wait {:.3} s, act {:.3} s, read {:.3} s, weight uploads {:.3} s, rest {:.3} s = {:.2} ms/token):",
            sink.completion_tokens,
            sum_wall,
            sum_wall * 1e3 / ntok,
            sum_wait,
            sum_act,
            sum_read,
            sum_wup,
            sum_rest,
            sum_rest * 1e3 / ntok
        );
        rows.sort_by(|a, b| {
            b.rest_s()
                .partial_cmp(&a.rest_s())
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        for row in &rows {
            let wall_ms = row.wall_s * 1e3 / ntok;
            let rest_ms = row.rest_s() * 1e3 / ntok;
            eprintln!(
                "ds4-server: inkling2 host phase: {} - {} calls ({:.1}/token), wall {:.2} ms/token, wait {:.2}, act {:.2}, read {:.2}, wup {:.2}, rest {:.2} ms/token ({:.1}% of rest, {:.1}% of wall)",
                row.name,
                row.calls,
                row.calls as f64 / ntok,
                wall_ms,
                row.wait_s * 1e3 / ntok,
                row.act_s * 1e3 / ntok,
                row.read_s * 1e3 / ntok,
                row.wup_s * 1e3 / ntok,
                rest_ms,
                if sum_rest > 0.0 {
                    100.0 * row.rest_s() / sum_rest
                } else {
                    0.0
                },
                if row.wall_s > 0.0 {
                    100.0 * row.rest_s() / row.wall_s
                } else {
                    0.0
                }
            );
        }
    }

    // Which of the token's ~1,236 round trips the wait actually sits in.
    // `runner_dispatch_stats` above aggregates every call site into one number,
    // so no round before this one could say. Opt-in, so the A/B arms of round 35
    // run on an unperturbed path.
    if site_mode == "1" || site_mode == "decode" {
        let rows = session.runner_dispatch_by_kernel();
        let total: f64 = rows.iter().map(|(_, _, s)| *s).sum();
        let ntok = sink.completion_tokens.max(1) as f64;
        eprintln!(
            "ds4-server: inkling2 wait by kernel ({site_mode}, {:.0} tokens, {total:.1} s):",
            ntok
        );
        for (name, n, secs) in &rows {
            let per_cb_ms = if *n > 0 { secs * 1e3 / *n as f64 } else { f64::NAN };
            eprintln!(
                "ds4-server: inkling2 wait by kernel: {name} - {n} cmd buffers, {secs:.1} s ({:.1}% of {total:.1} s), {per_cb_ms:.3} ms per command buffer, {:.2} s/token, {:.1} buffers/token",
                if total > 0.0 { 100.0 * secs / total } else { 0.0 },
                secs / ntok,
                *n as f64 / ntok
            );
        }
    }

    sink.flush_tail()?;
    sink.resolve_tools()?;
    let finish_reason = sink.finish.clone();
    let completion_tokens = sink.completion_tokens;
    emit_profile(profile, "ok", prompt_tokens, completion_tokens, tokenize_us, prefill_us, t_step, t_sample, t_emit);
    (sink.emit)(GenEvent::Done {
        finish_reason,
        prompt_tokens,
        completion_tokens,
    })
}

/// Inkling-2 generation loop: one token at a time on the Metal session
/// (`Inkling2DecodeSession`). The prompt is the model's own frame (round 19,
/// `build_chat_prompt_inkling2`: no BOS, `<|message_user|><|content_text|>` +

/// Same generation loop as [`generate_qwen`], backed by the in-process llama.cpp engine
/// ([`LlamaSession`]). The models routed here are Qwen-family (Qwen3.6-35B-A3B, Qwen3), so
/// the Qwen prompt build, stop markers, and the whole `TokenSink` pipeline are identical —
/// only the decode engine differs. Token IDs index the same GGUF vocab, so ds4-server's
/// tokenizer output feeds llama.cpp directly and its output detokenizes with the same Vocab.
#[cfg(feature = "llamacpp")]
fn generate_llama<F>(
    runner: &LlamaRunner,
    vocab: &Vocab,
    st: &SpecialTokens,
    req: &GenReq,
    emit: &mut F,
) -> std::io::Result<()>
where
    F: FnMut(GenEvent) -> std::io::Result<()>,
{
    let msgs: Vec<ChatMessage> = req
        .messages
        .iter()
        .map(|(r, c)| ChatMessage {
            role: r,
            content: c,
        })
        .collect();
    let prompt = vocab.build_chat_prompt_qwen(st, &msgs, req.think, req.tools.as_deref());
    observe_prompt_prefix(&prompt);
    let prompt_tokens = prompt.len();

    // A prompt longer than the context is DIAGNOSED HERE, with both numbers, not
    // discovered later as an opaque decode failure.
    //
    // Without this the oversized prompt reaches llama_decode, which returns rc=1,
    // and the client is told "llama_decode failed (rc=1) — prompt may exceed the
    // context": a guess, when the server knows the actual figures. Worse, it
    // arrives MID-STREAM, after the 200 and `response.created`, so Codex renders
    // "stream disconnected before completion: stream closed before
    // response.completed" and Claude Code renders nothing at all. Measured: an app
    // serving with `-c 4096` against Codex's ordinary first turn (46 KB of JSON,
    // ~12k tokens) failed exactly this way, and nothing in the message pointed at
    // the context setting that caused it.
    //
    // `>=`, not `>`: a prompt that exactly fills the context leaves nowhere to
    // decode the first token into.
    let n_ctx = runner.n_ctx() as usize;
    if prompt_tokens >= n_ctx {
        return emit(GenEvent::Error(format!(
            "prompt is {prompt_tokens} tokens but this server's context is {n_ctx} — \
             raise the Context setting (or serve with a larger -c) and retry"
        )));
    }

    // ── Speculative decode (draft-mtp) when the runner is armed for it ──
    // Drives SpecSession incrementally: prefill, then rounds of `step`, feeding
    // each accepted token through the SAME stop/detok/SSE pipeline as the plain
    // path. Any setup failure BEFORE the first emit falls back to plain decode so
    // serving never breaks; a mid-stream failure surfaces as an error like plain.
    if runner.spec_enabled() {
        match generate_llama_spec(runner, vocab, st, req, &prompt, prompt_tokens, emit)? {
            Some(()) => return Ok(()), // spec handled the whole request
            None => { /* fell back before emitting — continue to the plain path */ }
        }
    }

    let mut session = LlamaSession::new(runner);
    if let Err(e) = session.prefill(&prompt) {
        return emit(GenEvent::Error(format!("prefill failed: {e}")));
    }
    emit(GenEvent::Prefilled { prompt_tokens })?;

    let mut rng = SampleRng::new(req.seed);
    let max_tokens = req.max_tokens as usize;
    let mut sink = TokenSink {
        detok: StreamingDecoder::new(vocab),
        splitter: ThinkSplitter::new(req.think.enabled()),
        scanner: ToolScanner::new(req.tools.is_some()),
        content_acc: String::new(),
        completion_tokens: 0,
        finish: "length".to_string(),
        eos: st.eos,
        turn_end: -1,
        stop: &req.stop,
        emit,
    };

    let qwen_stops: Vec<i32> = [st.eos, st.user]
        .into_iter()
        .filter(|&id| id >= 0)
        .collect();

    let prof = std::env::var("DS4_LLAMA_PROFILE").is_ok();
    let (mut t_fault, mut t_sample, mut t_handle, mut t_step, mut nprof) =
        (0u128, 0u128, 0u128, 0u128, 0u128);

    while sink.completion_tokens < max_tokens {
        let p0 = Instant::now();
        if let Some(why) = logits_fault(session.logits()) {
            return (sink.emit)(GenEvent::Error(format!(
                "decode fault after {} tokens: {why}",
                sink.completion_tokens
            )));
        }
        let p1 = Instant::now();
        let tok = sample(session.logits(), &req.params, &mut rng);
        let p2 = Instant::now();
        if qwen_stops.contains(&tok) {
            sink.finish = "stop".to_string();
            break;
        }
        if sink.handle_token(tok)? {
            break;
        }
        let p3 = Instant::now();
        if let Err(e) = session.step(tok) {
            return (sink.emit)(GenEvent::Error(format!("decode step: {e}")));
        }
        if prof {
            t_fault += p1.duration_since(p0).as_micros();
            t_sample += p2.duration_since(p1).as_micros();
            t_handle += p3.duration_since(p2).as_micros();
            t_step += p3.elapsed().as_micros();
            nprof += 1;
        }
    }
    if prof && nprof > 0 {
        let n = nprof as f64;
        eprintln!(
            "ds4-llama-profile: n={nprof} per-tok: fault={:.3}ms sample={:.3}ms handle(detok+sse)={:.3}ms step(decode)={:.3}ms",
            t_fault as f64 / 1e3 / n, t_sample as f64 / 1e3 / n,
            t_handle as f64 / 1e3 / n, t_step as f64 / 1e3 / n,
        );
    }

    sink.flush_tail()?;
    sink.resolve_tools()?;
    let finish_reason = sink.finish.clone();
    let completion_tokens = sink.completion_tokens;
    (sink.emit)(GenEvent::Done {
        finish_reason,
        prompt_tokens,
        completion_tokens,
    })
}

/// draft-mtp speculative decode over the in-process llama.cpp engine, driving the
/// SAME `TokenSink` pipeline as [`generate_llama`]. Returns `Ok(Some(()))` when it
/// ran the whole request (streamed to completion or a mid-stream error was
/// surfaced), or `Ok(None)` when setup failed BEFORE any emit and the caller
/// should fall back to plain decode (nothing has been written to the client yet).
///
/// The speculator proposes up to n_max tokens/round; every returned token is the
/// TARGET model's own choice (draft only changes how many positions are verified
/// per GPU round), so the stream is what the target would produce — coherence is
/// preserved. Tokens are emitted one-by-one so streaming and stop-in-the-middle-
/// of-an-accepted-batch behave exactly as the plain path.
#[cfg(feature = "llamacpp")]
fn generate_llama_spec<F>(
    runner: &LlamaRunner,
    vocab: &Vocab,
    st: &SpecialTokens,
    req: &GenReq,
    prompt: &[i32],
    prompt_tokens: usize,
    emit: &mut F,
) -> std::io::Result<Option<()>>
where
    F: FnMut(GenEvent) -> std::io::Result<()>,
{
    // Setup (no emit yet): any failure → fall back to plain decode.
    let mut session = match SpecSession::new(runner) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("ds4-server: spec-decode unavailable ({e}); using plain decode");
            return Ok(None);
        }
    };
    let p = &req.params;
    if let Err(e) = session.prefill(prompt, p.temperature, p.top_k, p.top_p, p.min_p, req.seed) {
        eprintln!("ds4-server: spec prefill failed ({e}); using plain decode");
        return Ok(None);
    }
    // Committed from here on — emit exactly like the plain path.
    emit(GenEvent::Prefilled { prompt_tokens })?;

    let max_tokens = req.max_tokens as usize;
    let mut sink = TokenSink {
        detok: StreamingDecoder::new(vocab),
        splitter: ThinkSplitter::new(req.think.enabled()),
        scanner: ToolScanner::new(req.tools.is_some()),
        content_acc: String::new(),
        completion_tokens: 0,
        finish: "length".to_string(),
        eos: st.eos,
        turn_end: -1,
        stop: &req.stop,
        emit,
    };
    let qwen_stops: Vec<i32> = [st.eos, st.user]
        .into_iter()
        .filter(|&id| id >= 0)
        .collect();

    let prof = std::env::var("DS4_LLAMA_PROFILE").is_ok();
    let t_start = Instant::now();

    'outer: while sink.completion_tokens < max_tokens {
        let toks = session.step();
        if toks.is_empty() {
            break; // speculator exhausted (decode failure or eos-only)
        }
        // Emit each accepted token one-by-one so a stop mid-batch truncates exactly.
        for &tok in toks {
            if qwen_stops.contains(&tok) {
                sink.finish = "stop".to_string();
                break 'outer;
            }
            if sink.handle_token(tok)? {
                break 'outer;
            }
            if sink.completion_tokens >= max_tokens {
                break 'outer;
            }
        }
    }

    if prof {
        let (drafted, accepted) = session.stats();
        let n = sink.completion_tokens.max(1) as f64;
        let secs = t_start.elapsed().as_secs_f64().max(1e-9);
        let accept_rate = if drafted > 0 {
            100.0 * accepted as f64 / drafted as f64
        } else {
            0.0
        };
        eprintln!(
            "ds4-llama-spec: gen={} in {:.3}s = {:.2} tok/s | draft {}/{} = {:.1}% accept",
            sink.completion_tokens,
            secs,
            n / secs,
            accepted,
            drafted,
            accept_rate,
        );
    }

    sink.flush_tail()?;
    sink.resolve_tools()?;
    let finish_reason = sink.finish.clone();
    let completion_tokens = sink.completion_tokens;
    (sink.emit)(GenEvent::Done {
        finish_reason,
        prompt_tokens,
        completion_tokens,
    })?;
    Ok(Some(()))
}

/// Same generation loop as [`generate_qwen`] but backed by the hand-written bf16
/// safetensors engine ([`Bf16DecodeSession`], ~130 tok/s decode on M1 Ultra). The
/// model is the same dense Qwen2 / R1-Distill architecture, so the prompt build,
/// R1-Distill stop markers, and the entire `TokenSink` streaming pipeline are
/// identical — only the decode engine differs.
#[cfg(feature = "metal")]
fn generate_bf16<F>(
    runner: &Bf16DecodeRunner,
    vocab: &Vocab,
    st: &SpecialTokens,
    req: &GenReq,
    emit: &mut F,
) -> std::io::Result<()>
where
    F: FnMut(GenEvent) -> std::io::Result<()>,
{
    let msgs: Vec<ChatMessage> = req
        .messages
        .iter()
        .map(|(r, c)| ChatMessage {
            role: r,
            content: c,
        })
        .collect();
    let prompt = vocab.build_chat_prompt_qwen(st, &msgs, req.think, req.tools.as_deref());
    observe_prompt_prefix(&prompt);
    let prompt_tokens = prompt.len();

    // Same silent-cb-fault recovery as the Qwen path: an all-zero first-token
    // logits vector means a faulted Metal cb; retry, then fail loudly.
    let max_retries: u32 = std::env::var("DS4_PREFILL_ZERO_RETRIES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4);
    let mut session = Bf16DecodeSession::new(runner);
    let mut attempt = 0u32;
    loop {
        let err = session.prefill(&prompt).err();
        // NOT just all-zero: `all(|v| v == 0.0)` is FALSE for NaN, so the original
        // guard let the NaN fault mode straight through. See `logits_fault`.
        let logit_fault = err
            .is_none()
            .then(|| logits_fault(session.logits()))
            .flatten();
        if err.is_none() && logit_fault.is_none() {
            break;
        }
        let why = err
            .as_ref()
            .map(|e| e.to_string())
            .unwrap_or_else(|| "all-zero first-token logits (silent GPU cb fault)".to_string());
        if attempt >= max_retries {
            return emit(GenEvent::Error(format!(
                "prefill failed after {attempt} recovery attempts: {why}"
            )));
        }
        attempt += 1;
        eprintln!("ds4-server: prefill fault ({why}) — retry {attempt}/{max_retries}");
        session = Bf16DecodeSession::new(runner);
    }
    emit(GenEvent::Prefilled { prompt_tokens })?;

    let mut rng = SampleRng::new(req.seed);
    let max_tokens = req.max_tokens as usize;
    let mut sink = TokenSink {
        detok: StreamingDecoder::new(vocab),
        splitter: ThinkSplitter::new(req.think.enabled()),
        scanner: ToolScanner::new(req.tools.is_some()),
        content_acc: String::new(),
        completion_tokens: 0,
        finish: "length".to_string(),
        eos: st.eos,
        turn_end: -1,
        stop: &req.stop,
        emit,
    };

    let qwen_stops: Vec<i32> = [st.eos, st.user]
        .into_iter()
        .filter(|&id| id >= 0)
        .collect();

    while sink.completion_tokens < max_tokens {
        if let Some(why) = logits_fault(session.logits()) {
            return (sink.emit)(GenEvent::Error(format!(
                "decode fault after {} tokens: {why}",
                sink.completion_tokens
            )));
        }
        let tok = sample(session.logits(), &req.params, &mut rng);
        if qwen_stops.contains(&tok) {
            sink.finish = "stop".to_string();
            break;
        }
        if sink.handle_token(tok)? {
            break;
        }
        if let Err(e) = session.step(tok) {
            return (sink.emit)(GenEvent::Error(format!("decode step: {e}")));
        }
    }

    sink.flush_tail()?;
    sink.resolve_tools()?;
    let finish_reason = sink.finish.clone();
    let completion_tokens = sink.completion_tokens;
    (sink.emit)(GenEvent::Done {
        finish_reason,
        prompt_tokens,
        completion_tokens,
    })
}

/// Per-emitted-token streaming pipeline: detokenize → split `<think>` reasoning
/// vs content → tool-scan → emit, with stop-sequence detection. Shared by the
/// plain and the DSpark speculative decode paths so streaming behaves identically.
/// Does NOT advance the decode session (stepping is the caller's job).
struct TokenSink<'v, 'a, F> {
    detok: StreamingDecoder<'v>,
    splitter: ThinkSplitter,
    scanner: ToolScanner,
    content_acc: String,
    completion_tokens: usize,
    finish: String,
    eos: i32,
    /// A second token that also ends the turn, or -1. DeepSeek models sometimes
    /// stop producing an answer and start HALLUCINATING THE NEXT TURN rather than
    /// emitting eos; `<｜User｜〉` opening a new turn means the reply is over, so
    /// treating it as a stop is what GLM's list already did for `<|user|>`.
    /// -1 for model families whose turn-end is eos alone.
    turn_end: i32,
    stop: &'a [String],
    emit: &'a mut F,
}

impl<'v, 'a, F> TokenSink<'v, 'a, F>
where
    F: FnMut(GenEvent) -> std::io::Result<()>,
{
    /// Handle one freshly-chosen (but not-yet-stepped) token. Returns `Ok(true)`
    /// when generation should STOP — eos, a stop sequence appeared in the emitted
    /// content, or (via the propagated `Err`) the client disconnected. Increments
    /// `completion_tokens` for every non-eos token and updates `finish`.
    fn handle_token(&mut self, tok: i32) -> std::io::Result<bool> {
        if tok == self.eos || (self.turn_end >= 0 && tok == self.turn_end) {
            self.finish = "stop".to_string();
            return Ok(true);
        }
        self.completion_tokens += 1;
        let text = self.detok.push(tok as u32);
        if !text.is_empty() {
            let (reasoning, content) = self.splitter.feed(&text);
            if !reasoning.is_empty() {
                (self.emit)(GenEvent::Reasoning(reasoning))?;
            }
            if !content.is_empty() {
                let streamable = self.scanner.feed(&content);
                if !streamable.is_empty() {
                    self.content_acc.push_str(&streamable);
                    (self.emit)(GenEvent::Content(streamable))?;
                    if self
                        .stop
                        .iter()
                        .any(|s| !s.is_empty() && self.content_acc.contains(s))
                    {
                        self.finish = "stop".to_string();
                        return Ok(true);
                    }
                }
            }
        }
        Ok(false)
    }

    /// Flush the detok + think-split tail at end of stream (mirrors the original
    /// post-loop block; the stop-sequence result is intentionally ignored here).
    fn flush_tail(&mut self) -> std::io::Result<()> {
        let tail = self.detok.flush();
        if tail.is_empty() {
            return Ok(());
        }
        let (r, c) = self.splitter.flush(&tail);
        if !r.is_empty() {
            (self.emit)(GenEvent::Reasoning(r))?;
        }
        if !c.is_empty() {
            let streamable = self.scanner.feed(&c);
            if !streamable.is_empty() {
                self.content_acc.push_str(&streamable);
                (self.emit)(GenEvent::Content(streamable))?;
            }
        }
        Ok(())
    }

    /// Resolve any buffered tool-call block (sets `finish = "tool_calls"`).
    fn resolve_tools(&mut self) -> std::io::Result<()> {
        let (tool_calls, trailing) = self.scanner.finish();
        if let Some(calls) = tool_calls {
            if !calls.is_empty() {
                self.finish = "tool_calls".to_string();
                (self.emit)(GenEvent::ToolCalls(calls))?;
            }
        } else if !trailing.is_empty() {
            (self.emit)(GenEvent::Content(trailing))?;
        }
        Ok(())
    }
}

/// Greedy argmax (first max wins) — byte-identical to the `sampling::argmax` that
/// `sample()` uses for `temperature ≤ 0`, so the spec path emits exactly what the
/// plain greedy path would.
#[cfg(feature = "metal")]
fn argmax(logits: &[f32]) -> i32 {
    let mut best = 0i32;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best = i as i32;
        }
    }
    best
}

/// Reason a logits tensor cannot produce a token, or `None` if it is usable.
///
/// A faulted Metal cb completes with status != Error but hands back garbage. The
/// prefill guards already catch the ALL-ZERO mode; they are blind to the NaN mode,
/// because `all(|v| v == 0.0)` is false for NaN. Mid-DECODE there was no guard at
/// all, and every sampling path funnels a dead tensor to the same place:
/// `sample` skips non-finite values (`!v.is_finite() => continue`), finds no
/// candidate, and falls back to `argmax`; `argmax`'s `v > best_v` is false for NaN,
/// so `best` keeps its initial 0. Token 0 is `<｜begin▁of▁sentence｜>`, so the loop
/// streams BOS until max_tokens — silently, with finish_reason "length", at ANY
/// temperature. That is the BOS-spam bug.
///
/// Only TOTAL failure counts, so this can never mask a real prediction: a genuine
/// distribution always has at least one finite, non-zero logit.
fn logits_fault(logits: &[f32]) -> Option<&'static str> {
    if logits.is_empty() {
        return Some("empty logits tensor");
    }
    if !logits.iter().any(|v| v.is_finite()) {
        return Some("no finite logit (NaN/Inf) — faulted command buffer");
    }
    if logits.iter().all(|&v| v == 0.0) {
        return Some("all-zero logits — faulted command buffer");
    }
    None
}

/// Lazy thread-local DSpark CPU drafter (the server runs on ONE Metal thread, so a
/// thread-local is correct and avoids any locking). Loaded on the first greedy
/// request with `DS4_DSPARK=1`; a load failure is logged once and never retried.
#[cfg(feature = "metal")]
mod dspark_drafter {
    use ds4_engine::dspark::{confident_prefix_len, DraftRealWeights};
    use std::cell::RefCell;

    enum Slot {
        Untried,
        Failed,
        Ready(DraftRealWeights),
    }

    thread_local! {
        static DRAFTER: RefCell<Slot> = RefCell::new(Slot::Untried);
    }

    fn load() -> anyhow::Result<DraftRealWeights> {
        let module = std::env::var("DS4_DSPARK_Q8_GGUF")
            .map_err(|_| anyhow::anyhow!("DS4_DSPARK_Q8_GGUF not set"))?;
        let base = std::env::var("DS4_DSPARK_BASE_GGUF")
            .map_err(|_| anyhow::anyhow!("DS4_DSPARK_BASE_GGUF not set"))?;
        DraftRealWeights::load(&module)?.with_base(&base)
    }

    /// Ensure the drafter is loaded; cache success or failure. Returns whether it
    /// is ready. Logs exactly one line either way (the first time).
    pub fn ensure() -> bool {
        DRAFTER.with(|cell| {
            let mut slot = cell.borrow_mut();
            if matches!(*slot, Slot::Untried) {
                *slot = match load() {
                    Ok(d) => {
                        eprintln!("ds4-dspark: speculative decode ENABLED (CPU drafter loaded)");
                        Slot::Ready(d)
                    }
                    Err(e) => {
                        eprintln!(
                            "ds4-dspark: drafter load failed ({e}); \
                             falling back to non-speculative decode"
                        );
                        Slot::Failed
                    }
                };
            }
            matches!(*slot, Slot::Ready(_))
        })
    }

    /// One CPU draft round from the target's `main_hidden` tap: γ draft tokens
    /// trimmed to the confident prefix ℓ∈[1,γ]. Returns empty if the drafter is not
    /// ready or the draft errors (the round then degenerates to a single verified
    /// token — still byte-identical).
    pub fn draft(main_hidden: &[f32], anchor: i32, conf_threshold: f32) -> Vec<i32> {
        DRAFTER.with(|cell| {
            let slot = cell.borrow();
            let Slot::Ready(d) = &*slot else {
                return Vec::new();
            };
            match d.run_draft_real(main_hidden, anchor as u32, 0) {
                Ok((ids, _base_logits, confidence, _n_experts)) => {
                    let mut drafts: Vec<i32> = ids.iter().map(|&t| t as i32).collect();
                    let gamma = drafts.len().max(1);
                    let ell = confident_prefix_len(&confidence, conf_threshold).clamp(1, gamma);
                    drafts.truncate(ell);
                    drafts
                }
                Err(e) => {
                    eprintln!(
                        "ds4-dspark: draft round failed ({e}); proceeding without speculation"
                    );
                    Vec::new()
                }
            }
        })
    }
}

/// Incremental `<think>…</think>` splitter (port of ds4_server.c thinking_state,
/// 9287): classifies streamed text into reasoning (inside) vs content (outside),
/// consuming the tags. Buffers a short tail so tags spanning token boundaries
/// are detected.
struct ThinkSplitter {
    inside: bool,
    pending: String,
}

const TAG_OPEN: &str = "<think>";
const TAG_CLOSE: &str = "</think>";
const TAG_MAX_TAIL: usize = 7; // len("</think>") - 1

impl ThinkSplitter {
    fn new(inside: bool) -> Self {
        Self {
            inside,
            pending: String::new(),
        }
    }

    fn feed(&mut self, text: &str) -> (String, String) {
        self.pending.push_str(text);
        let mut reasoning = String::new();
        let mut content = String::new();
        loop {
            let (tag, bucket): (&str, &mut String) = if self.inside {
                (TAG_CLOSE, &mut reasoning)
            } else {
                (TAG_OPEN, &mut content)
            };
            if let Some(idx) = self.pending.find(tag) {
                bucket.push_str(&self.pending[..idx]);
                self.pending.drain(..idx + tag.len());
                self.inside = !self.inside;
                continue;
            }
            let keep = safe_tail(&self.pending);
            let emit_to = self.pending.len() - keep;
            bucket.push_str(&self.pending[..emit_to]);
            self.pending.drain(..emit_to);
            break;
        }
        (reasoning, content)
    }

    fn flush(&mut self, extra: &str) -> (String, String) {
        self.pending.push_str(extra);
        let rest = std::mem::take(&mut self.pending);
        if self.inside {
            (rest, String::new())
        } else {
            (String::new(), rest)
        }
    }
}

#[cfg(test)]
mod logits_fault_tests {
    use super::*;
    use crate::backend::sampling::{sample, SampleParams, SampleRng};

    /// THE TRAP, pinned. Every sampling path funnels an unusable logits tensor to
    /// `argmax`, which returns 0 because `v > best_v` is false for NaN. Token 0 is
    /// `<｜begin▁of▁sentence｜>`, which is why a faulted cb streams BOS forever.
    /// This documents existing behaviour (it passes before AND after the fix) — the
    /// guard exists so this value is never reached, not because argmax changed.
    #[test]
    fn nan_logits_sample_to_token_zero_at_any_temperature() {
        let nan = vec![f32::NAN; 512];
        let mut rng = SampleRng::new(0xD5);
        for &t in &[0.0f32, 0.8, 1.5] {
            let p = SampleParams {
                temperature: t,
                ..Default::default()
            };
            assert_eq!(
                sample(&nan, &p, &mut rng),
                0,
                "NaN logits must funnel to token 0 at temperature {t} — if this \
                 changed, the BOS-spam signature changed with it"
            );
        }
        assert_eq!(argmax(&nan), 0);
    }

    /// The fix: both dead-tensor modes are recognised BEFORE sampling.
    #[test]
    fn detects_both_fault_modes() {
        assert!(
            logits_fault(&[f32::NAN; 8]).is_some(),
            "NaN tensor must fault"
        );
        assert!(
            logits_fault(&[0.0; 8]).is_some(),
            "all-zero tensor must fault"
        );
        assert!(logits_fault(&[]).is_some(), "empty tensor must fault");
        assert!(
            logits_fault(&[f32::INFINITY, f32::NAN]).is_some(),
            "no finite value must fault"
        );
    }

    /// The all-zero-only guard that shipped at prefill was blind to NaN: this is
    /// the exact predicate it used, and it returns false for a dead NaN tensor.
    #[test]
    fn all_zero_predicate_alone_misses_nan() {
        let nan = [f32::NAN; 8];
        assert!(
            !nan.iter().all(|&v| v == 0.0),
            "all-zero test is FALSE for NaN — this is why the old prefill guard \
             let the NaN fault through"
        );
        assert!(
            logits_fault(&nan).is_some(),
            "the widened guard must catch it"
        );
    }

    /// Must never fire on a usable distribution, including sharply-peaked ones and
    /// ones that genuinely favour token 0 — the guard may not mask a real prediction.
    #[test]
    fn never_faults_on_a_usable_distribution() {
        assert!(logits_fault(&[0.1, -3.0, 2.5]).is_none());
        assert!(
            logits_fault(&[-1e30, -1e30, 4.0]).is_none(),
            "peaked is fine"
        );
        assert!(
            logits_fault(&[9.0, 0.0, 0.0]).is_none(),
            "real BOS win is fine"
        );
        // A single NaN among finite values is left alone deliberately: argmax still
        // returns a real token, and faulting here could mask a valid prediction.
        assert!(logits_fault(&[1.0, f32::NAN, 2.0]).is_none());
        // One non-zero value is enough to be usable.
        let mut mostly_zero = vec![0.0f32; 256];
        mostly_zero[7] = 0.5;
        assert!(logits_fault(&mostly_zero).is_none());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ds4_engine::tokenizer::Vocab;
    use std::cell::RefCell;

    // ASCII letters map identity through the GPT2 byte<->codepoint encoding, so a
    // letters-only vocab decodes token-by-token to the token string itself.
    fn letters_vocab(tokens: &[&str]) -> Vocab {
        Vocab::new(tokens.iter().map(|s| s.to_string()).collect(), vec![])
    }

    #[test]
    fn handle_token_streams_content_and_stops_on_stop_sequence() {
        let vocab = letters_vocab(&["Hel", "lo", "STOP", "after"]);
        let events: RefCell<Vec<GenEvent>> = RefCell::new(Vec::new());
        let mut emit = |e: GenEvent| -> std::io::Result<()> {
            events.borrow_mut().push(e);
            Ok(())
        };
        let stop = vec!["STOP".to_string()];
        let mut sink = TokenSink {
            detok: StreamingDecoder::new(&vocab),
            splitter: ThinkSplitter::new(false), // not thinking → all content
            scanner: ToolScanner::new(false),
            content_acc: String::new(),
            completion_tokens: 0,
            finish: "length".to_string(),
            eos: 99,
            turn_end: -1,
            stop: &stop,
            emit: &mut emit,
        };
        assert_eq!(sink.handle_token(0).unwrap(), false); // "Hel"
        assert_eq!(sink.handle_token(1).unwrap(), false); // "lo"
        assert_eq!(sink.completion_tokens, 2);
        // "STOP" makes content_acc contain the stop sequence → stop.
        assert_eq!(sink.handle_token(2).unwrap(), true);
        assert_eq!(sink.finish, "stop");
        assert_eq!(sink.completion_tokens, 3);
        drop(sink);

        let content: String = events
            .borrow()
            .iter()
            .filter_map(|e| {
                if let GenEvent::Content(s) = e {
                    Some(s.clone())
                } else {
                    None
                }
            })
            .collect();
        assert_eq!(content, "HelloSTOP");
    }

    #[test]
    fn handle_token_eos_stops_without_emitting_or_counting() {
        let vocab = letters_vocab(&["x"]);
        let events: RefCell<Vec<GenEvent>> = RefCell::new(Vec::new());
        let mut emit = |e: GenEvent| -> std::io::Result<()> {
            events.borrow_mut().push(e);
            Ok(())
        };
        let stop: Vec<String> = vec![];
        let mut sink = TokenSink {
            detok: StreamingDecoder::new(&vocab),
            splitter: ThinkSplitter::new(false),
            scanner: ToolScanner::new(false),
            content_acc: String::new(),
            completion_tokens: 0,
            finish: "length".to_string(),
            eos: 7,
            turn_end: -1,
            stop: &stop,
            emit: &mut emit,
        };
        assert_eq!(sink.handle_token(7).unwrap(), true); // eos
        assert_eq!(sink.finish, "stop");
        assert_eq!(sink.completion_tokens, 0); // eos is not counted
        drop(sink);
        assert!(events.borrow().is_empty()); // eos is not emitted
    }

    #[test]
    fn thinking_block_split() {
        let mut s = ThinkSplitter::new(true); // thinking → start inside
        let (r, c) = s.feed("reasoning text</think>final answer");
        assert_eq!(r, "reasoning text");
        assert_eq!(c, "final answer");
    }

    #[test]
    fn tag_spanning_chunks() {
        let mut s = ThinkSplitter::new(true);
        let (r1, c1) = s.feed("think bits</thi");
        assert_eq!(r1, "think bits");
        assert_eq!(c1, "");
        let (r2, c2) = s.feed("nk>done");
        assert_eq!(r2, "");
        assert_eq!(c2, "done");
    }

    #[test]
    fn non_thinking_is_all_content() {
        let mut s = ThinkSplitter::new(false);
        let (r, c) = s.feed("just content, no tags");
        assert_eq!(r, "");
        assert_eq!(c, "just content, no tags");
    }

    #[test]
    fn feed_emits_eagerly_when_no_partial_tag() {
        let mut s = ThinkSplitter::new(true);
        let (r, c) = s.feed("partial reasoning"); // no '<' → all emitted now
        assert_eq!(r, "partial reasoning");
        assert_eq!(c, "");
    }

    #[test]
    fn flush_emits_retained_tag_tail() {
        let mut s = ThinkSplitter::new(true);
        let (r1, _) = s.feed("reasoning<"); // trailing '<' retained as possible tag
        assert_eq!(r1, "reasoning");
        let (r2, c2) = s.flush(""); // no tag completed → emit the retained '<'
        assert_eq!(r2, "<");
        assert_eq!(c2, "");
    }
}

/// Bytes of trailing `s` to retain as a possible partial tag (≤ `TAG_MAX_TAIL`,
/// on a char boundary, only if it's a prefix of `<think>` or `</think>`).
fn safe_tail(s: &str) -> usize {
    let max = TAG_MAX_TAIL.min(s.len());
    let bytes = s.as_bytes();
    for back in (1..=max).rev() {
        let start = s.len() - back;
        if !s.is_char_boundary(start) {
            continue;
        }
        if bytes[start] == b'<' {
            let tail = &s[start..];
            if TAG_OPEN.starts_with(tail) || TAG_CLOSE.starts_with(tail) {
                return back;
            }
        }
    }
    0
}


/// Serve several DeepSeek-V4.1 requests in ONE decode loop (CRSI round 8,
/// `DS4_V41_SERVE_BATCH=1`). Each request gets its own session on its own
/// device slot and is prefilled on its own; while every live request sits at
/// the same position they decode through `V41DecodeSession::step_batch`, one
/// shared pass a token. Requests whose prompts differ in length cannot share a
/// position, so they decode one after another instead (still correct, no
/// batching). Returns one result per request, in order.
#[cfg(feature = "metal")]
pub fn generate_ds41_batch<F>(
    runner: &V41DecodeRunner,
    vocab: &Vocab,
    st: &SpecialTokens,
    reqs: &[GenReq],
    emits: &mut [F],
) -> Vec<std::io::Result<()>>
where
    F: FnMut(GenEvent) -> std::io::Result<()>,
{
    let n = reqs.len();
    let profile = std::env::var("DS4_SERVER_PROFILE").ok().as_deref() == Some("1");
    let mut results: Vec<Option<std::io::Result<()>>> = (0..n).map(|_| None).collect();
    let mut prompts = Vec::with_capacity(n);
    let mut tokenize_us = Vec::with_capacity(n);
    for r in reqs {
        let t0 = Instant::now();
        let msgs: Vec<ChatMessage> = r
            .messages
            .iter()
            .map(|(role, c)| ChatMessage { role, content: c })
            .collect();
        let p = vocab.build_chat_prompt(st, &msgs, r.think, r.tools.as_deref());
        observe_prompt_prefix(&p);
        prompts.push(p);
        tokenize_us.push(t0.elapsed().as_micros());
    }
    let mut sessions = Vec::with_capacity(n);
    for i in 0..n {
        match V41DecodeSession::with_slot(runner, i) {
            Ok(s) => sessions.push(s),
            Err(e) => {
                // A slot that cannot open fails every request: the batch shares a runner.
                for (j, emit) in emits.iter_mut().enumerate() {
                    results[j] = Some(emit(GenEvent::Error(format!("deepseek-v4.1 batch session {i}: {e}"))));
                }
                return results.into_iter().map(|r| r.unwrap()).collect();
            }
        }
    }
    let mut prefill_us = vec![0u128; n];
    let mut live = vec![true; n];
    for i in 0..n {
        let t1 = Instant::now();
        // DS4_V41_PREFIX_DISK: a known prompt adopts its full-prompt snapshot
        // instead of the per-position prefill, as the single-request path does.
        // Only an exact full-prompt match is taken, so the state is the one a
        // prefill of these tokens leaves (the served text is checked to be
        // byte-identical by the bench).
        let disk = v41_disk_snapshot_path(&prompts[i]).and_then(|path| {
            match sessions[i].load_snapshot(&path) {
                Ok(s) if s.tokens() == prompts[i].as_slice() => Some((path, s)),
                _ => None,
            }
        });
        let r = match disk {
            Some((path, snap)) => {
                eprintln!("ds4-prefix: batch session {i} adopted {} ({} tokens) from disk", path.display(), prompts[i].len());
                sessions[i].adopt(&snap)
            }
            None => sessions[i].prefill(&prompts[i]).map(|_| ()),
        };
        prefill_us[i] = t1.elapsed().as_micros();
        let err = match r {
            Err(e) => Some(format!("deepseek-v4.1 prefill: {e}")),
            Ok(_) => logits_fault(sessions[i].logits()).map(|why| format!("deepseek-v4.1 prefill fault: {why}")),
        };
        if let Some(msg) = err {
            results[i] = Some(emits[i](GenEvent::Error(msg)));
            live[i] = false;
            continue;
        }
        if let Err(e) = emits[i](GenEvent::Prefilled { prompt_tokens: prompts[i].len() }) {
            results[i] = Some(Err(e));
            live[i] = false;
        }
    }

    let mut rngs: Vec<SampleRng> = reqs.iter().map(|r| SampleRng::new(r.seed)).collect();
    let mut sinks: Vec<_> = emits
        .iter_mut()
        .zip(reqs)
        .map(|(emit, r)| TokenSink {
            detok: StreamingDecoder::new(vocab),
            splitter: ThinkSplitter::new(r.think.enabled()),
            scanner: ToolScanner::new(r.tools.is_some()),
            content_acc: String::new(),
            completion_tokens: 0,
            finish: "length".to_string(),
            eos: st.eos,
            turn_end: -1,
            stop: &r.stop,
            emit,
        })
        .collect();
    let (mut t_step, mut t_sample, mut t_emit) = (vec![0u128; n], vec![0u128; n], vec![0u128; n]);
    let same_len = prompts.iter().all(|p| p.len() == prompts[0].len());
    let mut batched_steps = 0usize;
    loop {
        // Choose each live request's next token; drop the ones that finish.
        let mut toks: Vec<(usize, i32)> = Vec::new();
        for i in 0..n {
            if !live[i] {
                continue;
            }
            if sinks[i].completion_tokens >= reqs[i].max_tokens as usize {
                live[i] = false;
                continue;
            }
            if let Some(why) = logits_fault(sessions[i].logits()) {
                let done = sinks[i].completion_tokens;
                results[i] = Some((sinks[i].emit)(GenEvent::Error(format!(
                    "deepseek-v4.1 decode fault after {done} tokens: {why}"
                ))));
                live[i] = false;
                continue;
            }
            let ts = Instant::now();
            let tok = sample(sessions[i].logits(), &reqs[i].params, &mut rngs[i]);
            t_sample[i] += ts.elapsed().as_micros();
            if tok == st.eos {
                sinks[i].finish = "stop".to_string();
                live[i] = false;
                continue;
            }
            let ts = Instant::now();
            match sinks[i].handle_token(tok) {
                Ok(true) => {
                    live[i] = false;
                    continue;
                }
                Ok(false) => {}
                Err(e) => {
                    results[i] = Some(Err(e));
                    live[i] = false;
                    continue;
                }
            }
            t_emit[i] += ts.elapsed().as_micros();
            toks.push((i, tok));
        }
        if toks.is_empty() {
            break;
        }
        let ts = Instant::now();
        let step_err: Option<String> = if same_len && toks.len() > 1 {
            let want: Vec<usize> = toks.iter().map(|(i, _)| *i).collect();
            let tokens: Vec<i32> = toks.iter().map(|(_, t)| *t).collect();
            let mut refs: Vec<&mut V41DecodeSession> = sessions
                .iter_mut()
                .enumerate()
                .filter(|(i, _)| want.contains(i))
                .map(|(_, s)| s)
                .collect();
            batched_steps += 1;
            V41DecodeSession::step_batch(&mut refs, &tokens).err().map(|e| e.to_string())
        } else {
            let mut err = None;
            for (i, tok) in &toks {
                if let Err(e) = sessions[*i].step(*tok) {
                    err = Some(e.to_string());
                    break;
                }
            }
            err
        };
        let el = ts.elapsed().as_micros();
        for (i, _) in &toks {
            t_step[*i] += el;
        }
        if let Some(e) = step_err {
            for (i, _) in &toks {
                results[*i] = Some((sinks[*i].emit)(GenEvent::Error(format!("deepseek-v4.1 decode step: {e}"))));
                live[*i] = false;
            }
        }
    }
    eprintln!(
        "ds4-batch: {n} requests, {batched_steps} shared steps, prompts {:?}",
        prompts.iter().map(|p| p.len()).collect::<Vec<_>>()
    );
    for i in 0..n {
        if results[i].is_some() {
            continue;
        }
        let sink = &mut sinks[i];
        let r = (|| {
            sink.flush_tail()?;
            sink.resolve_tools()?;
            emit_profile(
                profile,
                "ok",
                prompts[i].len(),
                sink.completion_tokens,
                tokenize_us[i],
                prefill_us[i],
                t_step[i],
                t_sample[i],
                t_emit[i],
            );
            (sink.emit)(GenEvent::Done {
                finish_reason: sink.finish.clone(),
                prompt_tokens: prompts[i].len(),
                completion_tokens: sink.completion_tokens,
            })
        })();
        results[i] = Some(r);
    }
    results.into_iter().map(|r| r.unwrap()).collect()
}
