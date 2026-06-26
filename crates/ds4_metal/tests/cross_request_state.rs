//! Cross-request / cross-session state leaks.
//!
//! A ds4-server process serves MANY requests SEQUENTIALLY on ONE Metal worker
//! thread (`ds4_server/src/lib.rs` worker loop). Anything set once and not reset
//! therefore couples request N to request N-1. A SINGLE-REQUEST test is blind to
//! this class of bug BY CONSTRUCTION — every test here simulates TWO requests.
//!
//! Prior art (the mechanism this file exists to hold down):
//!   * commit b6e4f1dc5 "fix chunk-prefill commit_every=2 leaking across requests
//!     → all-zeros" — fixed ONE symptom.
//!   * The mechanism (process-global env as an inter-function transport) survived
//!     and re-formed the same all-zeros pair in `decode_runner.rs`.
//!
//! These tests are CPU-only: a source-level lint plus PURE re-implementations of
//! the flag-resolution logic. No Metal, no model, no GPU.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

fn repo_root() -> PathBuf {
    // crates/ds4_metal → repo root
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .expect("repo root")
        .to_path_buf()
}

// ───────────────────────── source-level lint ─────────────────────────

/// Is line `n` (1-based) inside a `#[cfg(test)]`-gated module?
///
/// Tracks brace depth and accepts a test module under ANY name — `mod tests`,
/// `mod flash_attn_fallback_tests`, `mod specialized_pipeline_tests`, … A naive
/// `^\s*mod tests` matcher MISSES the differently-named ones and reports
/// test-only `set_var`s as library code (that false positive is why this is
/// spelled out).
fn test_mod_mask(src: &str) -> Vec<bool> {
    let mut mask = Vec::new();
    let mut depth: i32 = 0;
    let mut test_depth: Option<i32> = None;
    let mut cfg_test_pending = false;
    for line in src.lines() {
        // Strip line comments so braces inside them don't move the depth.
        let code = match line.find("//") {
            Some(i) => &line[..i],
            None => line,
        };
        if test_depth.is_none() {
            if code.contains("#[cfg(test)]") {
                cfg_test_pending = true;
            } else if cfg_test_pending && code.trim_start().starts_with("mod ") {
                test_depth = Some(depth);
                cfg_test_pending = false;
            } else if !code.trim().is_empty() && !code.trim_start().starts_with('#') {
                cfg_test_pending = false;
            }
        }
        mask.push(test_depth.is_some());
        depth += code.matches('{').count() as i32 - code.matches('}').count() as i32;
        if let Some(td) = test_depth {
            if depth <= td {
                test_depth = None;
            }
        }
    }
    mask
}

fn rs_files(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let Ok(rd) = std::fs::read_dir(dir) else {
        return out;
    };
    for e in rd.flatten() {
        let p = e.path();
        if p.is_dir() {
            out.extend(rs_files(&p));
        } else if p.extension().is_some_and(|x| x == "rs") {
            out.push(p);
        }
    }
    out.sort();
    out
}

/// Count non-test `std::env::set_var` sites per file, relative to the repo root.
fn library_set_var_sites() -> HashMap<String, Vec<usize>> {
    let root = repo_root();
    let mut found: HashMap<String, Vec<usize>> = HashMap::new();
    for crate_dir in [
        "crates/ds4_metal/src",
        "crates/ds4_engine/src",
        "crates/ds4_server/src",
    ] {
        for f in rs_files(&root.join(crate_dir)) {
            let Ok(src) = std::fs::read_to_string(&f) else {
                continue;
            };
            // `src/bin/*` are standalone binaries, not the request-serving library.
            let rel = f.strip_prefix(&root).unwrap().to_string_lossy().to_string();
            if rel.contains("/bin/") {
                continue;
            }
            let mask = test_mod_mask(&src);
            for (i, line) in src.lines().enumerate() {
                // Skip COMMENTS: several files discuss `env::set_var` in doc comments
                // explaining why it is a hazard (e.g. ds4_engine/src/lib.rs:89), and
                // counting prose as an occurrence made a clean file read as an offender.
                let t = line.trim_start();
                if t.starts_with("//") || t.starts_with("/*") || t.starts_with('*') {
                    continue;
                }
                if line.contains("env::set_var") && !mask[i] {
                    found.entry(rel.clone()).or_default().push(i + 1);
                }
            }
        }
    }
    found
}

/// RATCHET: process-global `set_var` in library code is the mechanism behind the
/// recurring all-zeros bug. This freezes the KNOWN sites. Adding a new one fails
/// this test on purpose — resolve config ONCE into a struct and pass it down
/// instead (see `PrefillPlan` in the simulations below).
///
/// Every allowlisted file is a KNOWN offender, not an endorsement. The intended
/// direction is DOWN.
#[test]
fn no_new_set_var_in_library_code() {
    // file → number of tolerated non-test set_var sites.
    let allow: HashMap<&str, usize> = HashMap::from([
        // KNOWN-BAD: env used as an inter-function transport for prefill routing.
        // Tracked by the cross-request leak audit; must shrink to 0. Of these, the
        // ones on the SERVER's request path (~1747-1761, ~1802-1828) are the leaks;
        // the rest are bench/A-B entry points on `impl DecodeRunner`.
        ("crates/ds4_metal/src/decode_runner.rs", 29),
        // Save/restore Drop guard (FuseCapGuard) — the CORRECT pattern if env must
        // be used at all: it captures the prior value and restores it on every exit.
        ("crates/ds4_metal/src/single_buffer_encoder.rs", 2),
        // Startup-only, process-scoped: DS4_GGUF_PATH for the pread fast path, plus the
        // DS4_KV_REUSE server default. Both are in `run_with_shutdown` (server argument
        // handling, once per process, before the worker loop exists), so neither can
        // couple request N to request N-1 -- the leak this ratchet exists to catch.
        ("crates/ds4_server/src/lib.rs", 2),
        // Per-request prefill retry transport, but now in the SAVE/RESTORE form this
        // ratchet recommends: `generate_ds` captures the operator's DS4_PREFILL_PERTOKEN
        // once (gen.rs:293), overrides it for a fault retry (:330), and restores the prior
        // value on every exit (:295 via restore_pertoken) -- mirroring FuseCapGuard in
        // single_buffer_encoder.rs. Budget 2 covers the restore arm AND the override; the
        // old budget of 1 predates the guard and counted only the override.
        //
        // Still env rather than a passed-down field, so the direction remains DOWN.
        ("crates/ds4_server/src/gen.rs", 2),
        // Startup-only, process-scoped: CLI/config plumbing in `fn main` before the
        // worker loop exists (DS4_LOCK_FILE and friends). These run ONCE at process
        // start, so they cannot couple request N to request N-1 -- the leak this
        // ratchet exists to catch. Same rationale as the ds4_server/src/lib.rs entry
        // above; main.rs simply never had one, so it was measured against budget 0.
        ("crates/ds4_server/src/main.rs", 4),
    ]);

    let found = library_set_var_sites();
    let mut problems = Vec::new();
    for (file, lines) in &found {
        let budget = allow.get(file.as_str()).copied().unwrap_or(0);
        if lines.len() > budget {
            problems.push(format!(
                "{file}: {} non-test set_var sites (budget {budget}) at lines {lines:?}",
                lines.len()
            ));
        }
    }
    assert!(
        problems.is_empty(),
        "process-global env::set_var in library code is a CROSS-REQUEST LEAK mechanism \
         (request N-1's value survives into request N). Resolve config ONCE into a \
         struct and pass it down.\n{}",
        problems.join("\n")
    );
}

/// The lint must not silently pass because it stopped finding anything (a broken
/// scanner would make `no_new_set_var_in_library_code` vacuously green).
#[test]
fn lint_scanner_actually_sees_the_known_sites() {
    let found = library_set_var_sites();
    assert!(
        found.contains_key("crates/ds4_metal/src/decode_runner.rs"),
        "scanner found no library set_var in decode_runner.rs — the scanner is broken, \
         not the code. found={found:#?}"
    );
    assert!(
        found.contains_key("crates/ds4_server/src/gen.rs"),
        "scanner found no library set_var in gen.rs — scanner broken. found={found:#?}"
    );
}

/// The test-module detector must recognise a test mod under a NON-`tests` name.
/// `macos.rs` gates its env-mutating fidelity tests behind
/// `#[cfg(test)] mod flash_attn_fallback_tests`; a naive matcher reports those as
/// library code.
#[test]
fn test_mod_mask_handles_non_tests_module_names() {
    let src = "\
fn library_fn() {}
#[cfg(test)]
mod flash_attn_fallback_tests {
    #[test]
    fn t() { std::env::set_var(\"X\", \"1\"); }
}
fn after() { let _ = 1; }
";
    let mask = test_mod_mask(src);
    let set_var_line = src.lines().position(|l| l.contains("set_var")).unwrap();
    assert!(
        mask[set_var_line],
        "set_var inside #[cfg(test)] mod <other-name> must be masked"
    );
    let after = src.lines().position(|l| l.contains("fn after")).unwrap();
    assert!(
        !mask[after],
        "code after the test mod closes must NOT be masked"
    );
}

// ─────────────── pure two-request simulation: env as transport ───────────────

/// A pure stand-in for the process-global environment.
#[derive(Default, Clone)]
struct Env(HashMap<String, String>);

impl Env {
    fn get(&self, k: &str) -> Option<&str> {
        self.0.get(k).map(|s| s.as_str())
    }
    fn set(&mut self, k: &str, v: &str) {
        self.0.insert(k.to_string(), v.to_string());
    }
    fn remove(&mut self, k: &str) {
        self.0.remove(k);
    }
    fn is_err(&self, k: &str) -> bool {
        !self.0.contains_key(k)
    }
}

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
enum Route {
    PerToken,
    SingleChunk,
    MultiChunk,
}

const RAW_CAP: usize = 128;
const SINGLE_CHUNK_CAP: usize = 3000;
const MULTI_CHUNK_CAP: usize = 8000;

/// Faithful pure model of `DecodeSession::prefill` route resolution
/// (`decode_runner.rs` ~1701-1723) and its flag defaulting (~1747-1761).
///
/// Mirrors the SHAPE under test: reads process-global env, and defaults flags
/// with an `is_err()` guard that a previous request can pre-empt.
fn resolve_route_and_default_flags(env: &mut Env, len: usize) -> Route {
    let force_pertoken = env.get("DS4_PREFILL_PERTOKEN") == Some("1");
    let explicit_chunk = env
        .get("DS4_PREFILL_CHUNK")
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&k| k >= 1);
    let auto_chunk =
        !force_pertoken && explicit_chunk.is_none() && len > RAW_CAP && len <= SINGLE_CHUNK_CAP;
    let auto_multichunk = !force_pertoken
        && explicit_chunk.is_none()
        && len > SINGLE_CHUNK_CAP
        && len <= MULTI_CHUNK_CAP
        && env.get("DS4_CHUNK_MULTI") != Some("0");
    let use_chunk = len > 0 && (explicit_chunk.is_some() || auto_chunk || auto_multichunk);

    if use_chunk {
        for flag in [
            "DS4_CHUNK_BATCHED_IDX",
            "DS4_CHUNK_ATTN_NOSYNC",
            "DS4_CHUNK_FUSED_COMP",
            "DS4_ATTN_OUT_GEMM",
            "DS4_CHUNK_PHASE_A_BATCH",
            "DS4_CHUNK_DEFER_RESYNC",
            "DS4_CHUNK_BATCH_ROUTER",
            "DS4_CHUNK_HASH_GPU",
            "DS4_CHUNK_POOL_SCRATCH",
        ] {
            if env.is_err(flag) {
                env.set(flag, "1");
            }
        }
        if auto_multichunk && env.is_err("DS4_CHUNK_MULTI") {
            env.set("DS4_CHUNK_MULTI", "1");
        }
    }

    if !use_chunk {
        Route::PerToken
    } else if auto_multichunk {
        Route::MultiChunk
    } else {
        Route::SingleChunk
    }
}

/// FINDING 1 — `gen.rs:140` unconditionally `remove_var`s `DS4_PREFILL_PERTOKEN`,
/// destroying an OPERATOR-SET value that no request ever restores.
///
/// Request 1 does X, leaving S:
///   operator launches with DS4_PREFILL_PERTOKEN=1 (documented in ds4_app_ffi:111
///   as "forces per-token for any caller that wants the … faithful path").
///   Request 1 prefills healthily on the FIRST attempt, then `remove_var` fires.
/// Request 2 then Y:
///   the var is now UNSET → force_pertoken=false → auto-routes to CHUNK, silently
///   disobeying the operator for the whole remaining life of the process.
///
/// "unset" and "set to the default" are NOT the same thing here — that is the trap.
#[test]
fn operator_pertoken_survives_a_healthy_request() {
    let mut env = Env::default();
    env.set("DS4_PREFILL_PERTOKEN", "1"); // operator's explicit, global choice

    // Request 1: healthy prefill, no retry needed.
    let r1 = resolve_route_and_default_flags(&mut env, 2000);
    assert_eq!(r1, Route::PerToken, "request 1 must honour the operator");
    gen_prefill_epilogue(&mut env, /*retried=*/ false);

    // Request 2: identical request, identical operator config.
    let r2 = resolve_route_and_default_flags(&mut env, 2000);
    assert_eq!(
        r2,
        Route::PerToken,
        "request 2 silently ignored operator DS4_PREFILL_PERTOKEN=1 — request 1's \
         unconditional remove_var (gen.rs:140) destroyed it. A per-request override \
         must SAVE and RESTORE the prior value (see FuseCapGuard in \
         single_buffer_encoder.rs), or be passed down as a field instead of env."
    );
}

/// Pure model of the `gen.rs` prefill epilogue: the unconditional
/// `std::env::remove_var("DS4_PREFILL_PERTOKEN")` at gen.rs:140 / gen.rs:122.
fn gen_prefill_epilogue(env: &mut Env, _retried: bool) {
    env.remove("DS4_PREFILL_PERTOKEN");
}

/// FINDING 1b — the same `remove_var` also leaks the RETRY decision's cleanup onto
/// an operator value, so a request that DID retry cannot be distinguished from one
/// that did not. Encodes the intended contract: the retry override is
/// request-scoped, the operator value is process-scoped.
#[test]
fn pertoken_retry_override_is_request_scoped_not_process_scoped() {
    let mut env = Env::default();
    // No operator value: the retry may set it, and MUST clean it up.
    // Request 1 faults once, retries via per-token.
    env.set("DS4_PREFILL_PERTOKEN", "1");
    let session_forced = true;
    gen_prefill_epilogue(&mut env, session_forced);
    assert!(
        env.is_err("DS4_PREFILL_PERTOKEN"),
        "a retry-scoped override must not outlive its request"
    );

    // Request 2 must start from the operator's baseline (unset here) …
    let r2 = resolve_route_and_default_flags(&mut env, 2000);
    assert_eq!(
        r2,
        Route::SingleChunk,
        "request 2 must re-route from a clean baseline"
    );

    // … and with an operator value present, the retry must RESTORE it, not drop it.
    let mut env2 = Env::default();
    env2.set("DS4_PREFILL_PERTOKEN", "1");
    let saved = env2.get("DS4_PREFILL_PERTOKEN").map(|s| s.to_string());
    env2.set("DS4_PREFILL_PERTOKEN", "1"); // retry override
    match saved {
        Some(v) => env2.set("DS4_PREFILL_PERTOKEN", &v),
        None => env2.remove("DS4_PREFILL_PERTOKEN"),
    }
    assert_eq!(
        env2.get("DS4_PREFILL_PERTOKEN"),
        Some("1"),
        "save/restore (not remove) is the correct epilogue"
    );
}

/// FINDING 2 — `DS4_CHUNK_MULTI` is set by request 1 and NEVER reset
/// (`decode_runner.rs:1759`), so it leaks into request 2's chunk encoding.
///
/// Request 1 does X, leaving S:
///   a 4000-token prompt auto-routes to MULTI-chunk → `set_var("DS4_CHUNK_MULTI","1")`.
/// Request 2 then Y:
///   a 2000-token prompt auto-routes to SINGLE-chunk (auto_multichunk=false), but
///   `single_buffer_encoder.rs:3031` still reads the leaked global:
///     `let allow_multichunk = var("DS4_CHUNK_MULTI") == Some("1")`
///   so the encoder enables chunk_start>0 multi-chunk cores for a request the
///   router never classified as multi-chunk. The encoder's view of the route and
///   the router's view DISAGREE — decided by the PREVIOUS request's length.
#[test]
fn chunk_multi_does_not_leak_from_a_long_request_into_a_short_one() {
    let mut env = Env::default();

    // Request 1: long prompt → multi-chunk.
    let r1 = resolve_route_and_default_flags(&mut env, 4000);
    assert_eq!(r1, Route::MultiChunk);

    // Request 2: short prompt → single-chunk. The ROUTER says single-chunk …
    let r2 = resolve_route_and_default_flags(&mut env, 2000);
    assert_eq!(r2, Route::SingleChunk);

    // … but what does the ENCODER see? (single_buffer_encoder.rs:3031)
    let encoder_allow_multichunk = env.get("DS4_CHUNK_MULTI") == Some("1");
    assert!(
        !encoder_allow_multichunk,
        "request 2 routed as SINGLE-chunk, but the encoder still sees \
         DS4_CHUNK_MULTI=1 leaked from request 1's 4000-token prompt \
         (decode_runner.rs:1759 sets it, nothing resets it). The route must be \
         resolved ONCE into a PrefillPlan and passed to the encoder, not \
         rediscovered from process-global env."
    );
}

/// FINDING 2b — a request's route must depend ONLY on that request. Two identical
/// requests must resolve identically no matter what ran before them. This is the
/// general invariant; the specific leaks above are instances of it.
#[test]
fn route_resolution_is_independent_of_request_history() {
    let len = 2000;

    // Fresh process → request A.
    let mut fresh = Env::default();
    let solo = resolve_route_and_default_flags(&mut fresh, len);

    // Process that already served a 4000-token request → request A again.
    let mut used = Env::default();
    let _ = resolve_route_and_default_flags(&mut used, 4000);
    let after_history = resolve_route_and_default_flags(&mut used, len);

    assert_eq!(
        solo, after_history,
        "route must not depend on the previous request's length"
    );
    assert_eq!(
        fresh.0,
        used.0,
        "the resolved FLAG STATE for an identical request differs depending on what \
         ran before it — request N's GPU encoding is a function of request N-1. \
         Leaked keys: {:?}",
        used.0
            .iter()
            .filter(|(k, v)| fresh.0.get(*k) != Some(*v))
            .collect::<Vec<_>>()
    );
}

// ─────────── resolve-once-and-pass-down: the shape that fixes this ───────────

/// The MECHANISM fix: resolve every prefill decision ONCE, at the top of the
/// request, into a plain value that is passed down the call chain. No global, so
/// no reset to forget, and no `is_err()` guard for a previous request to pre-empt.
///
/// This is the shape `single_buffer_encoder.rs`'s `FuseCapGuard` gropes toward
/// (it at least SAVES and RESTORES); a plan struct removes the need for a guard.
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
struct PrefillPlan {
    route: Route,
    allow_multichunk: bool,
    pool_scratch: bool,
}

impl PrefillPlan {
    /// `defaults` are the PROCESS-scoped operator config (read once at startup).
    /// `len` is the only REQUEST-scoped input.
    fn resolve(defaults: &Env, len: usize) -> Self {
        let force_pertoken = defaults.get("DS4_PREFILL_PERTOKEN") == Some("1");
        let auto_chunk = !force_pertoken && len > RAW_CAP && len <= SINGLE_CHUNK_CAP;
        let auto_multichunk = !force_pertoken && len > SINGLE_CHUNK_CAP && len <= MULTI_CHUNK_CAP;
        let route = if auto_multichunk {
            Route::MultiChunk
        } else if auto_chunk {
            Route::SingleChunk
        } else {
            Route::PerToken
        };
        Self {
            route,
            // Derived from THIS request's route — not from a global another
            // request may have written.
            allow_multichunk: route == Route::MultiChunk,
            pool_scratch: route != Route::PerToken,
        }
    }
}

#[test]
fn resolved_plan_is_history_independent() {
    let defaults = Env::default();
    let a = PrefillPlan::resolve(&defaults, 2000);
    let _long = PrefillPlan::resolve(&defaults, 4000); // a "previous request"
    let b = PrefillPlan::resolve(&defaults, 2000);
    assert_eq!(
        a, b,
        "a resolved plan cannot be perturbed by another request"
    );
    assert!(
        !a.allow_multichunk,
        "a single-chunk plan never enables multi-chunk cores"
    );
}

#[test]
fn resolved_plan_honours_operator_pertoken_on_every_request() {
    let mut defaults = Env::default();
    defaults.set("DS4_PREFILL_PERTOKEN", "1");
    for req in 0..3 {
        let p = PrefillPlan::resolve(&defaults, 2000);
        assert_eq!(
            p.route,
            Route::PerToken,
            "request {req} must honour the operator"
        );
    }
}

// ────────── resolved-once config that a LATER model must re-resolve ──────────

/// A pure model of `moe.rs`'s `ROUTER_SCALE`:
///     static ROUTER_SCALE: OnceLock<f32>;
///     pub fn set_router_scale(v: f32) { let _ = ROUTER_SCALE.set(v); }   // ← drops!
///     pub fn router_scale() -> f32 { *ROUTER_SCALE.get().unwrap_or(&1.5) }
///
/// `OnceLock::set` returns Err when already initialised; `let _ =` DISCARDS it.
struct OnceScale(std::sync::OnceLock<f32>);
impl OnceScale {
    fn new() -> Self {
        Self(std::sync::OnceLock::new())
    }
    fn set(&self, v: f32) {
        let _ = self.0.set(v); // verbatim moe.rs:132
    }
    fn get(&self) -> f32 {
        *self.0.get().unwrap_or(&1.5)
    }
}

/// FINDING 3 — a second model loaded in ONE process keeps the FIRST model's
/// router scale.
///
/// Load 1 does X, leaving S: a Flash GGUF (`expert_weights_scale`=1.5) loads →
///   `set_router_scale(1.5)` initialises the OnceLock.
/// Load 2 then Y: the user switches models in Ds4LocalLLM (`ds4app_server_stop`
///   → `ds4app_server_start` with a different path — same PROCESS, the app
///   persists). A PRO GGUF (scale=2.5) loads → `decode_runner.rs:180` calls
///   `set_router_scale(2.5)` → `OnceLock::set` returns Err → SILENTLY DROPPED.
///   Every MoE weight for model 2 is then computed with model 1's 1.5, and
///   `macos.rs:4626` / `deferred.rs:10930` pick their kernel path on
///   `router_scale() != 1.5` — so model 2 also takes the WRONG specialised
///   kernel. No error, just quietly wrong output.
#[test]
fn second_model_load_updates_the_router_scale() {
    let scale = OnceScale::new();

    scale.set(1.5); // model 1: Flash
    assert_eq!(scale.get(), 1.5);

    scale.set(2.5); // model 2: PRO, loaded into the same process
    assert_eq!(
        scale.get(),
        2.5,
        "the PRO model's expert_weights_scale was silently dropped — OnceLock::set \
         returns Err once initialised and moe.rs:132 `let _ =` discards it, so model 2 \
         routes with model 1's scale. Use an AtomicU32/Mutex that can be re-set per \
         model load, or hang the scale off the model struct instead of a process global."
    );
}

/// FINDING 3b — the same `OnceLock` also makes load order load-bearing: a model
/// that never sets a scale inherits the PREVIOUS model's instead of the 1.5
/// default. "never set" and "set to the default" must not diverge.
#[test]
fn model_without_scale_metadata_does_not_inherit_the_previous_models_scale() {
    let scale = OnceScale::new();
    scale.set(2.5); // model 1: PRO
                    // model 2 has no `expert_weights_scale` key → set_router_scale never called
                    // → the documented default is 1.5 ("Defaults to 1.5 (Flash) when unset").
    assert_eq!(
        scale.get(),
        1.5,
        "a model with no expert_weights_scale metadata must fall back to the documented \
         1.5 default, but it inherits the PREVIOUS model's 2.5 from the process-global \
         OnceLock. Per-model config must live on the model."
    );
}

/// A pure model of `quantized_experts.rs`'s GGUF pread fast path:
///     static GGUF_BASE: AtomicUsize;                 // re-stored on EVERY load
///     static GGUF_FILE: OnceLock<Option<File>>;      // opened ONCE, from env
///     GGUF_FILE.get_or_init(|| env::var("DS4_GGUF_PATH")…open())
struct PreadPath {
    base: std::sync::atomic::AtomicUsize,
    file: std::sync::OnceLock<Option<String>>, // stand-in: the resolved path
}

impl PreadPath {
    fn new() -> Self {
        Self {
            base: std::sync::atomic::AtomicUsize::new(0),
            file: std::sync::OnceLock::new(),
        }
    }
    /// `quantized_experts.rs:918` — re-stored on every expert-tensor load.
    fn on_model_load(&self, mmap_base: usize) {
        self.base
            .store(mmap_base, std::sync::atomic::Ordering::Relaxed);
    }
    /// `quantized_experts.rs:980` — resolved from env exactly ONCE, forever.
    fn resolved_file(&self, env: &Env) -> Option<&String> {
        self.file
            .get_or_init(|| env.get("DS4_GGUF_PATH").map(|s| s.to_string()))
            .as_ref()
    }
}

/// FINDING 4 — `GGUF_FILE` pins model 1's fd while `GGUF_BASE` follows model 2.
///
/// Load 1 does X, leaving S: model 1 loads → `DS4_GGUF_PATH=/models/flash.gguf`,
///   `GGUF_BASE`=model 1's mmap base, and the first `pread_span` initialises
///   `GGUF_FILE` to model 1's fd.
/// Load 2 then Y: model 2 loads in the same process → `lib.rs:109` sets
///   `DS4_GGUF_PATH=/models/pro.gguf` and `GGUF_BASE` moves to model 2's base,
///   but `GGUF_FILE` is ALREADY initialised → still model 1's fd. `pread_span`
///   then computes `off = src - base_model2` and preads it from MODEL 1's file:
///   a valid read of the WRONG bytes at a plausible offset. Expert weights are
///   silently garbage; only an out-of-range offset (pread → 0) fails safe.
#[test]
fn pread_path_follows_the_currently_loaded_model() {
    let p = PreadPath::new();
    let mut env = Env::default();

    // Model 1.
    env.set("DS4_GGUF_PATH", "/models/flash.gguf");
    p.on_model_load(0x1000_0000);
    assert_eq!(
        p.resolved_file(&env).map(|s| s.as_str()),
        Some("/models/flash.gguf")
    );

    // Model 2, same process.
    env.set("DS4_GGUF_PATH", "/models/pro.gguf");
    p.on_model_load(0x9000_0000); // GGUF_BASE follows model 2 …

    assert_eq!(
        p.resolved_file(&env).map(|s| s.as_str()),
        Some("/models/pro.gguf"),
        "GGUF_BASE moved to model 2 but GGUF_FILE still points at model 1 — pread would \
         read model 1's bytes at model 2's offsets (silently wrong expert weights). The \
         file handle and the mmap base must be updated TOGETHER, as one struct owned by \
         the model, not two independent process globals with different lifetimes."
    );
}

/// FINDING 4b — `GGUF_FILE` caches a FAILURE forever: if the first `pread_span`
/// runs before `DS4_GGUF_PATH` is set, `None` is memoised and the SSD-stream
/// fast path (~4 GB/s pread vs ~1.3 GB/s cold-mmap fault) stays disabled for the
/// life of the process, even once the path IS set. Order-dependent performance.
#[test]
fn pread_path_recovers_if_first_resolution_happened_too_early() {
    let p = PreadPath::new();
    let mut env = Env::default();

    // First touch before the server set DS4_GGUF_PATH → resolves to None …
    assert_eq!(p.resolved_file(&env), None);

    // … then the path becomes available.
    env.set("DS4_GGUF_PATH", "/models/flash.gguf");
    assert_eq!(
        p.resolved_file(&env).map(|s| s.as_str()),
        Some("/models/flash.gguf"),
        "a None resolved before DS4_GGUF_PATH was set is memoised FOREVER by the \
         OnceLock, permanently disabling the pread fast path. Cache the SUCCESS, retry \
         the failure — or resolve the handle at model load, where the path is known."
    );
}

// ───────────── pools keyed by a value that repeats across requests ─────────────

/// A pure model of `deferred.rs`'s `CHUNK_SCRATCH_POOL`:
///     thread_local! { static CHUNK_SCRATCH_POOL:
///         RefCell<HashMap<(&'static str, usize), metal::Buffer>> }
/// keyed by (name, element-count) where the count is `k_positions * …` — i.e. a
/// function of PROMPT LENGTH. Entries are inserted and pinned GPU-resident
/// (`pin_pooled_resident`), and there is NO removal, no cap, no LRU, and no
/// per-request clear anywhere in the crate.
#[derive(Default)]
struct ScratchPool {
    map: HashMap<(&'static str, usize), usize>, // key → bytes pinned
}

impl ScratchPool {
    /// `pooled_scratch_f32`: reuse by (key, n) or create+pin.
    fn get_or_create(&mut self, key: &'static str, n: usize) {
        self.map.entry((key, n)).or_insert(n * 4);
    }
    fn pinned_bytes(&self) -> usize {
        self.map.values().sum()
    }
    fn entries(&self) -> usize {
        self.map.len()
    }
}

/// Model of one chunk prefill's pooled allocations. `n` scales with prompt length.
fn chunk_prefill_allocs(pool: &mut ScratchPool, k_positions: usize) {
    const D_FFN: usize = 2048;
    const D_EMBD: usize = 2048;
    const N_EXPERTS: usize = 256;
    pool.get_or_create("moe_mid", k_positions * 6 * D_FFN);
    pool.get_or_create("router_logits_k", k_positions * N_EXPERTS);
    pool.get_or_create("moe_mmid_out", k_positions * D_EMBD);
    pool.get_or_create("hc_carrier_a", k_positions * D_EMBD);
    pool.get_or_create("hc_carrier_b", k_positions * D_EMBD);
}

/// FINDING 5 — the pinned scratch pool grows without bound across requests,
/// because its key includes the prompt length.
///
/// Request 1 does X, leaving S: a 3000-token prompt allocates and PINS
///   ("moe_mid", 3000*6*d_ffn) etc. into a thread_local map on the long-lived
///   Metal worker thread. Nothing ever removes it.
/// Request 2 then Y: a 2999-token prompt MISSES every key (the length is part of
///   the key), allocating and pinning a second full set. Every distinct prompt
///   length permanently adds another pinned working set. A server that sees N
///   distinct prompt lengths pins ~N× the intended O(1) pool — a monotonic
///   residency climb across requests, which is exactly the shape that shows up
///   as a "footprint collapse" several requests in, on a box with headroom.
///
/// This is default-on: `decode_runner.rs:1747-1755` sets DS4_CHUNK_POOL_SCRATCH=1
/// for every chunk prefill.
#[test]
fn scratch_pool_does_not_grow_with_distinct_prompt_lengths() {
    let mut pool = ScratchPool::default();

    // Ten requests, each a slightly different prompt length (the normal case for
    // a chat server — no two user prompts tokenize to the same length).
    for len in 2990..3000 {
        chunk_prefill_allocs(&mut pool, len);
    }

    let single = {
        let mut p = ScratchPool::default();
        chunk_prefill_allocs(&mut p, 3000);
        p.pinned_bytes()
    };

    assert!(
        pool.pinned_bytes() <= single * 2,
        "the pinned scratch pool grew to {} MB / {} entries after 10 requests of \
         DIFFERENT lengths (one request pins {} MB). The pool key is \
         (name, k_positions*…) so every distinct prompt length pins a fresh working \
         set FOREVER — CHUNK_SCRATCH_POOL (deferred.rs:277) has no cap, no LRU, and no \
         per-request clear. Key the pool on the MAX extent (allocate once at the cap \
         and sub-range it), or clear/unpin it at request end.",
        pool.pinned_bytes() / (1024 * 1024),
        pool.entries(),
        single / (1024 * 1024),
    );
}

/// FINDING 5b — a pooled buffer is handed to request 2 WITHOUT being zeroed
/// ("The buffer is NOT zeroed", deferred.rs:1215). That is sound only while every
/// producer writes the FULL extent. Two same-length requests share the buffer, so
/// any partial write leaks request 1's data into request 2's activations.
/// Documents the contract the pool relies on.
#[test]
fn same_length_requests_share_a_pooled_buffer_that_is_never_zeroed() {
    let mut pool = ScratchPool::default();
    chunk_prefill_allocs(&mut pool, 3000); // request 1
    let after_first = pool.entries();
    chunk_prefill_allocs(&mut pool, 3000); // request 2, same length
    assert_eq!(
        pool.entries(),
        after_first,
        "request 2 reuses request 1's buffers by construction (same key). This is the \
         documented CALLER CONTRACT: every producer MUST write the full extent, since \
         the buffer carries request 1's bytes. Any partial writer is a cross-request \
         data leak."
    );
}
