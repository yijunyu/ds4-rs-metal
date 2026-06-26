//! `ds4-server` — OpenAI/Anthropic-compatible HTTP server for DS4-Flash.
//!
//! Fused dual-engine binary: `--engine optimized` (default) drives our pure-Rust
//! Metal engine (`ds4_metal::DecodeRunner`); `--engine reference` runs antirez's
//! glm52 C engine in-process (compiled by build.rs, exported as
//! `ds4_antirez_server_main`). The selector is pre-parsed and stripped; the
//! remaining argv is passed VERBATIM to whichever engine's own parser owns it.
//!
//! All of our request handling lives in the library (`lib.rs`) so the same server
//! can be embedded in-process by `Ds4LocalLLM.app` (via `ds4_app_ffi`).

use ds4_server::Config;
#[cfg(ds4_have_reference)]
use std::ffi::CString;
use std::os::raw::{c_char, c_int};

// antirez glm52 "reference" engine — its server `main`, renamed by build.rs.
// Present only when build.rs found the glm52 sources (cfg `ds4_have_reference`).
#[cfg(ds4_have_reference)]
extern "C" {
    fn ds4_antirez_server_main(argc: c_int, argv: *const *const c_char) -> c_int;
}

/// Run the antirez reference engine with `args` (its own `parse_options` handles
/// them). Diverges: his server loops on success; on exit we forward his code.
fn run_reference_engine(args: &[String]) -> ! {
    #[cfg(ds4_have_reference)]
    {
        // argv[0] + the verbatim passthrough args → a NUL-terminated C argv.
        let cstrs: Vec<CString> = std::iter::once(String::from("ds4-server"))
            .chain(args.iter().cloned())
            .map(|s| CString::new(s).unwrap_or_else(|_| CString::new("_").unwrap()))
            .collect();
        let mut ptrs: Vec<*const c_char> = cstrs.iter().map(|c| c.as_ptr()).collect();
        ptrs.push(std::ptr::null());
        let argc = (ptrs.len() - 1) as c_int;
        // SAFETY: `cstrs` outlives the call; `ptrs` is a valid argc/argv+NULL.
        let code = unsafe { ds4_antirez_server_main(argc, ptrs.as_ptr()) };
        std::process::exit(code);
    }
    #[cfg(not(ds4_have_reference))]
    {
        let _ = args;
        eprintln!(
            "ds4-server: --engine reference is unavailable — the antirez glm52 reference \
             engine was not compiled into this binary. Rebuild on macOS with DS4_GLM52_DIR \
             pointing at the glm52 worktree."
        );
        std::process::exit(2);
    }
}

/// The engine binary's stable identity. This is what the app-side `EngineUpdater`
/// compares against an `engine.json` manifest's `version` to decide whether to
/// pull a newer engine — it is the ONE contract the framework relies on to
/// version the (fast-moving) kernels independently of the (slow-moving) app.
/// Sourced from the crate's Cargo version so a release bump is the single source
/// of truth.
const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Load `--config <path>` (see the call site) and turn it into engine env + a
/// synthesized argv fragment for the normal parser. Returns the fragment; mutates
/// `engine` from the JSON `engine` field unless the CLI set `--engine` explicitly.
///
/// Kept forgiving on shape (a `Value`, not a strict struct): the app owns the
/// writer, and an unknown extra field must not stop the engine from starting. Only
/// a missing `model` or unreadable/invalid JSON is fatal, handled at the call site.
/// The App Group shared between `Ds4LocalLLM.app` and this engine when it runs as
/// an `SMAppService` LaunchAgent. Must match `Ds4Paths.appGroup` on the Swift side
/// and the `com.apple.security.application-groups` entitlement.
const APP_GROUP: &str = "group.org.purs.Ds4LocalLLM";

/// Resolve a `--config` value. Absolute paths pass through. The `@appgroup/<name>`
/// form is resolved against the shared App Group container — the only channel a
/// STATIC LaunchAgent plist has to a per-serve config, since the container path
/// embeds the user's home and cannot be baked into the bundled plist.
///
/// Resolved via `getpwuid(getuid())` rather than `$HOME`: an `SMAppService` agent
/// from a sandboxed app has `$HOME` redirected to its own container, but the group
/// container lives under the REAL home, which `pw_dir` still reports under sandbox.
fn resolve_config_path(spec: &str) -> Result<std::path::PathBuf, String> {
    if let Some(name) = spec.strip_prefix("@appgroup/") {
        let home = real_home().ok_or("cannot determine home directory for @appgroup/ config")?;
        Ok(std::path::Path::new(&home)
            .join("Library/Group Containers")
            .join(APP_GROUP)
            .join(name))
    } else {
        Ok(std::path::PathBuf::from(spec))
    }
}

/// The real home directory from the password database — unaffected by a sandbox's
/// `$HOME` redirection, unlike `std::env::var("HOME")`.
fn real_home() -> Option<String> {
    // SAFETY: getpwuid returns a pointer to a static/thread-local passwd struct
    // valid until the next getpw* call; we copy pw_dir out immediately.
    unsafe {
        let pw = libc::getpwuid(libc::getuid());
        if pw.is_null() {
            return None;
        }
        let dir = (*pw).pw_dir;
        if dir.is_null() {
            return None;
        }
        Some(std::ffi::CStr::from_ptr(dir).to_string_lossy().into_owned())
    }
}

/// Redirect this process's stdout+stderr to `engine.log` in the App Group container.
///
/// The bundled LaunchAgent plist has NO `StandardErrorPath` (and it can't — a static
/// plist cannot embed the user's home), so everything the engine prints is otherwise
/// discarded. That made serve failures opaque: the antirez reference engine's
/// non-blocking single-instance lock prints "another ds4 process is already running;
/// refusing to start" and `exit(2)`s, but the app never saw it and sat on "Loading
/// now" forever. Capturing to a readable file (via the real home, like the config)
/// lets the app surface the actual reason. Truncated per launch so it reflects the
/// current serve attempt. Best-effort: on any failure the engine still runs.
fn redirect_stdio_to_group_log() {
    let Some(home) = real_home() else { return };
    let path = std::path::Path::new(&home)
        .join("Library/Group Containers")
        .join(APP_GROUP)
        .join("engine.log");
    let Ok(cpath) = std::ffi::CString::new(path.to_string_lossy().as_bytes()) else {
        return;
    };
    // SAFETY: open()/dup2()/close() with a valid NUL-terminated path; fds are ints we
    // own. On any error we leave the original fds untouched.
    unsafe {
        let fd = libc::open(
            cpath.as_ptr(),
            libc::O_WRONLY | libc::O_CREAT | libc::O_TRUNC,
            0o644,
        );
        if fd < 0 {
            return;
        }
        libc::dup2(fd, libc::STDOUT_FILENO);
        libc::dup2(fd, libc::STDERR_FILENO);
        if fd > libc::STDERR_FILENO {
            libc::close(fd);
        }
    }
}

fn apply_config_file(
    spec: &str,
    engine: &mut String,
    engine_from_cli: bool,
) -> Result<Vec<String>, String> {
    let path = resolve_config_path(spec)?;
    let path = path.to_string_lossy();
    let path = path.as_ref();
    let text = std::fs::read_to_string(path).map_err(|e| format!("cannot read {path}: {e}"))?;
    let v: serde_json::Value =
        serde_json::from_str(&text).map_err(|e| format!("invalid JSON: {e}"))?;

    // Engine env knobs (mode, residency budget). Applied before the model loads.
    if let Some(env) = v.get("env").and_then(|e| e.as_object()) {
        for (k, val) in env {
            if let Some(s) = val.as_str() {
                std::env::set_var(k, s);
            } else if !val.is_null() {
                // Numbers/bools written without quotes still map to a string env value.
                std::env::set_var(k, val.to_string());
            }
        }
    }

    // `engine`: config picks the engine only when the CLI did not.
    if !engine_from_cli {
        if let Some(e) = v.get("engine").and_then(|e| e.as_str()) {
            *engine = e.to_string();
        }
    }
    let optimized = engine == "optimized" || engine.is_empty();

    // Synthesize the argv the normal parser understands. `-m/--host/--port/-c` are
    // common to both engines; `--raw-cap`/`--warm-weights` are ours only (antirez's
    // reference parser would reject them), so gate those on the optimized engine.
    let model = v
        .get("model")
        .and_then(|m| m.as_str())
        .filter(|s| !s.is_empty())
        .ok_or("missing required field `model`")?;
    let mut out = vec!["-m".to_string(), model.to_string()];
    if let Some(h) = v.get("host").and_then(|h| h.as_str()) {
        out.push("--host".into());
        out.push(h.to_string());
    }
    if let Some(p) = v.get("port").and_then(|p| p.as_u64()) {
        out.push("--port".into());
        out.push(p.to_string());
    }
    if let Some(c) = v.get("ctx").and_then(|c| c.as_u64()) {
        out.push("-c".into());
        out.push(c.to_string());
    }
    // Speculative decode (in-process llama.cpp engine only). The MAS LaunchAgent
    // has no other channel to enable it, so mirror the CLI flags here from
    // `spec_type` / `draft_model`. Gated on the engine so the reference/optimized
    // parsers never see a flag they don't own.
    if engine == "llamacpp" || engine == "llamacpp-ds4" {
        if let Some(t) = v
            .get("spec_type")
            .and_then(|t| t.as_str())
            .filter(|s| !s.is_empty())
        {
            out.push("--spec-type".into());
            out.push(t.to_string());
        }
        if let Some(d) = v
            .get("draft_model")
            .and_then(|d| d.as_str())
            .filter(|s| !s.is_empty())
        {
            out.push("--spec-draft-model".into());
            out.push(d.to_string());
        }
    }
    if optimized {
        // `raw_cap` is a 0-means-default sentinel (the app publishes `rawCap = 0` →
        // "engine default 128"). The subprocess path drops the flag entirely for 0; the
        // config channel MUST do the same. Passing `--raw-cap 0` sets `cfg.raw_cap =
        // Some(0)`, which the engine turns into `0.max(1) = 1` — a KV ring ONE row deep,
        // which garbles DeepSeek-V4's latent-KV path (v4-flash produced word-salad on
        // the MAS LaunchAgent while Qwen/1.5B, which don't use raw_cap, were fine).
        if let Some(r) = v.get("raw_cap").and_then(|r| r.as_u64()).filter(|r| *r > 0) {
            out.push("--raw-cap".into());
            out.push(r.to_string());
        }
        if v.get("warm").and_then(|w| w.as_bool()).unwrap_or(false) {
            out.push("--warm-weights".into());
        }
    } else {
        // The reference (antirez) engine reads NO `DS4_*` env vars for out-of-core
        // streaming — it only takes CLI flags. The subprocess path (ServerController)
        // translates `DS4_SSD_STREAM`/`DS4_SSD_CACHE_GB` into `--ssd-streaming*`; the
        // LaunchAgent config channel must do the SAME here, or a model that only fits
        // via SSD streaming (GLM-5.2 → ~201 GiB) trips the memory guard and the agent
        // exits before serving. The `env` map above already set these into our env.
        // Value-aware: `DS4_SSD_STREAM=0` must NOT enable streaming.
        if std::env::var("DS4_SSD_STREAM")
            .map(|s| s != "0")
            .unwrap_or(false)
        {
            out.push("--ssd-streaming".into());
            if let Ok(gb) = std::env::var("DS4_SSD_CACHE_GB") {
                if gb.parse::<u64>().is_ok() {
                    out.push("--ssd-streaming-cache-experts".into());
                    out.push(format!("{gb}GB"));
                }
            }
        }
    }
    Ok(out)
}

fn main() {
    let argv: Vec<String> = std::env::args().collect();

    // `--version` / `-V`: print the stable engine identity and exit. Handled
    // BEFORE engine routing and before -m/--model is required, so the updater can
    // query either engine's version without loading a model. Prints a bare
    // version line so `ds4-server --version` is trivially machine-parseable.
    if argv.iter().skip(1).any(|a| a == "--version" || a == "-V") {
        println!("{VERSION}");
        return;
    }

    // `--llamacpp-selftest`: prove the statically-linked llama.cpp libs link + run and the
    // ggml backends (esp. Metal) registered. Feature-gated; a no-op message otherwise.
    if argv.iter().skip(1).any(|a| a == "--llamacpp-selftest") {
        #[cfg(feature = "llamacpp")]
        ds4_server::llamacpp::selftest();
        #[cfg(not(feature = "llamacpp"))]
        eprintln!("ds4-server: built without the `llamacpp` feature");
        return;
    }

    // `--spec-selftest <model.gguf>`: in-process draft-mtp speculative decode vs a
    // no-spec baseline on the same model + prompt. Proves the COMMON-layer link + API
    // path and measures the decode speedup. Optional `--n-predict N` / `--n-max K`.
    if argv.iter().skip(1).any(|a| a == "--spec-selftest") {
        #[cfg(feature = "llamacpp")]
        {
            let arg_val = |name: &str| -> Option<String> {
                let mut it = argv.iter();
                while let Some(a) = it.next() {
                    if a == name {
                        return it.next().cloned();
                    }
                    if let Some(v) = a.strip_prefix(&format!("{name}=")) {
                        return Some(v.to_string());
                    }
                }
                None
            };
            let model = arg_val("--spec-selftest")
                .or_else(|| std::env::var("DS4_GGUF").ok())
                .unwrap_or_default();
            let n_predict = arg_val("--n-predict")
                .and_then(|s| s.parse().ok())
                .unwrap_or(128);
            let n_max = arg_val("--n-max").and_then(|s| s.parse().ok()).unwrap_or(3);
            if model.is_empty() {
                eprintln!(
                    "usage: ds4-server --spec-selftest <model.gguf> [--n-predict N] [--n-max K]"
                );
                std::process::exit(2);
            }
            ds4_server::llamacpp::spec_selftest(&model, n_predict, n_max);
        }
        #[cfg(not(feature = "llamacpp"))]
        eprintln!("ds4-server: built without the `llamacpp` feature");
        return;
    }

    // Engine selector (dumb router): pre-parse `--engine optimized|reference`,
    // strip it + argv[0], and pass the rest verbatim to the chosen engine.
    let mut engine = String::from("optimized");
    let mut engine_from_cli = false;
    let mut config_path: Option<String> = None;
    let mut rest: Vec<String> = Vec::new();
    let mut it = argv.iter().skip(1);
    while let Some(a) = it.next() {
        if a == "--engine" {
            if let Some(v) = it.next() {
                engine = v.clone();
                engine_from_cli = true;
            }
        } else if let Some(v) = a.strip_prefix("--engine=") {
            engine = v.to_string();
            engine_from_cli = true;
        } else if a == "--config" {
            config_path = it.next().cloned();
        } else if let Some(v) = a.strip_prefix("--config=") {
            config_path = Some(v.to_string());
        } else {
            rest.push(a.clone());
        }
    }

    // `--config <path.json>`: the dynamic-config channel for a LaunchAgent.
    //
    // A bundled `SMAppService.agent` plist has STATIC `ProgramArguments` and does
    // NOT inherit the app's environment, so the per-serve knobs the app normally
    // sets via `setenv` (mode, residency budget) plus model/host/port/ctx cannot
    // reach the engine any other way. The app writes them to a JSON file in the App
    // Group container and points the agent at it. Fields:
    //   { "model", "host", "port", "ctx", "raw_cap", "warm", "engine",
    //     "spec_type", "draft_model",
    //     "env": { "DS4_SSD_STREAM": "1", "DS4_RESIDENCY_BUDGET_GB": "48", ... } }
    // `spec_type`/`draft_model` apply only to the llamacpp engine (see apply_config_file).
    // Every field is optional except `model`; `env` is applied verbatim BEFORE the
    // engine loads (it reads these at model-load time). Explicit CLI flags still win
    // (config-derived args are prepended, so the last-wins parse below overrides
    // them). A malformed/unreadable config is fatal — a LaunchAgent that silently
    // served defaults would be a worse failure than not starting.
    if let Some(path) = config_path.as_deref() {
        // Launched via the LaunchAgent (its stdout/stderr are swallowed). Capture them
        // to a readable App Group log BEFORE anything can fail, so a serve that never
        // comes up is diagnosable instead of an opaque endless spinner.
        redirect_stdio_to_group_log();
        match apply_config_file(path, &mut engine, engine_from_cli) {
            Ok(mut synthesized) => {
                synthesized.extend(rest);
                rest = synthesized;
            }
            Err(e) => {
                eprintln!("ds4-server: --config {path}: {e}");
                std::process::exit(2);
            }
        }
    }

    match engine.as_str() {
        "reference" => {
            // The antirez engine's single-instance lock (ds4.c ds4_acquire_instance_lock)
            // defaults to /tmp/ds4.lock and exit(2)s if it can't open it. The sandboxed MAS
            // LaunchAgent CANNOT write /tmp ("Operation not permitted") → GLM/DS4-Flash on the
            // reference engine never served (the app's Serve spun forever). Point the lock at
            // this process's sandbox-writable temp dir (TMPDIR → the app container under MAS).
            if std::env::var_os("DS4_LOCK_FILE").is_none() {
                std::env::set_var("DS4_LOCK_FILE", std::env::temp_dir().join("ds4.lock"));
            }
            // antirez's ds4_metal.m compiles its Metal library from ~19 `.metal` SOURCE
            // files it reads at runtime from a RELATIVE `metal/` dir (else it aborts with
            // "metal backend unavailable"). The subprocess path sets the child's cwd to the
            // bundled shader base; the MAS LaunchAgent plist has NO `WorkingDirectory`, so
            // launchd starts us at `/` and the lookup fails. Self-locate the bundle's
            // `Contents/Resources/ds4-reference-metal/` (relative to this executable at
            // `Contents/MacOS/ds4-server`) and cd there — only when `metal/` isn't already
            // reachable, so a dev run or the already-chdir'd subprocess path is untouched.
            if !std::path::Path::new("metal/flash_attn.metal").exists() {
                if let Ok(exe) = std::env::current_exe() {
                    // exe = .../Contents/MacOS/ds4-server[-laguna] → Contents = parent().parent()
                    if let Some(contents) = exe.parent().and_then(|p| p.parent()) {
                        // Two-engine split: the laguna binary (ds4-server-laguna) is built
                        // from the ds4-laguna superset and needs ITS shader set; the default
                        // binary is built from glm52-wt (fast, coherent GLM streaming) and
                        // needs ds4-reference-metal. Pair each binary with its own kernels by
                        // exe name — an antirez binary with laguna shaders is incoherent.
                        let exe_name = exe.file_name().and_then(|n| n.to_str()).unwrap_or("");
                        let sub = if exe_name.contains("laguna") {
                            "Resources/ds4-reference-metal-laguna"
                        } else {
                            "Resources/ds4-reference-metal"
                        };
                        let base = contents.join(sub);
                        if base.join("metal/flash_attn.metal").exists() {
                            let _ = std::env::set_current_dir(&base);
                        }
                    }
                }
            }
            run_reference_engine(&rest)
        }
        "optimized" | "" => {} // fall through to our engine
        // External engines (llama.cpp / ollama) are an APP-side concept: the app runs
        // them behind `ds4-server --bridge` as a spawned subprocess. That path does not
        // exist inside a sandboxed SMAppService LaunchAgent (which cannot spawn anything),
        // and the config channel can still carry one from a stale per-model override. So
        // coerce to our in-process engine with a warning rather than exit(2)-crash-looping
        // the agent. (The app also gates these out of the picker under the sandbox.)
        // llama.cpp: with the `llamacpp` feature it is LINKED IN and served in-process
        // (falls through to the model-load path below, `cfg.engine` routes it). Without the
        // feature there is nothing to run, so coerce to optimized rather than crash-loop.
        #[cfg(feature = "llamacpp")]
        "llamacpp" | "llamacpp-ds4" => {}
        #[cfg(not(feature = "llamacpp"))]
        "llamacpp" | "llamacpp-ds4" => {
            eprintln!(
                "ds4-server: built without the `llamacpp` feature — falling back to the \
                 optimized engine"
            );
        }
        // ollama can never run in-process (it is a separate daemon); always coerce.
        "ollama" => {
            eprintln!(
                "ds4-server: engine `ollama` is not runnable in this process — falling back \
                 to the optimized engine"
            );
        }
        other => {
            eprintln!("ds4-server: unknown --engine `{other}` (use optimized|reference)");
            std::process::exit(2);
        }
    }

    // ---- optimized (our) engine — parse `rest` into Config ----
    let mut cfg = Config::default();
    // Route the in-process llama.cpp engine when selected (feature-gated; coerced to
    // optimized above otherwise, so cfg.engine stays "optimized"). Two variants share the
    // engine and differ only in the Q4_K Metal kernel, selected via GGML_METAL_Q4K_DS4 which
    // ggml reads at Metal-device init — so it MUST be set before the engine loads:
    //   • "llamacpp-ds4" → the tile-rs vectorized kernel (=1; also the compiled-in default)
    //   • "llamacpp"     → stock ggml kernel (=0)
    #[cfg(feature = "llamacpp")]
    if engine == "llamacpp" || engine == "llamacpp-ds4" {
        cfg.engine = engine.clone();
        std::env::set_var(
            "GGML_METAL_Q4K_DS4",
            if engine == "llamacpp-ds4" { "1" } else { "0" },
        );
    }
    let mut bridge: Option<String> = None;
    let mut count_tokens_json: Option<String> = None;
    let mut i = 0;
    while i < rest.len() {
        match rest[i].as_str() {
            "-m" | "--model" => {
                i += 1;
                if let Some(v) = rest.get(i) {
                    cfg.model = v.clone();
                }
            }
            "--host" => {
                i += 1;
                if let Some(v) = rest.get(i) {
                    cfg.host = v.clone();
                }
            }
            "--port" => {
                i += 1;
                if let Some(p) = rest.get(i).and_then(|s| s.parse().ok()) {
                    cfg.port = p;
                }
            }
            "-c" | "--ctx" => {
                i += 1;
                if let Some(c) = rest.get(i).and_then(|s| s.parse().ok()) {
                    cfg.ctx = c;
                }
            }
            "--raw-cap" | "--raw_cap" => {
                i += 1;
                if let Some(r) = rest.get(i).and_then(|s| s.parse().ok()) {
                    cfg.raw_cap = Some(r);
                }
            }
            "--count-tokens" => {
                i += 1;
                count_tokens_json = rest.get(i).cloned();
            }
            "--bridge" => {
                i += 1;
                bridge = rest.get(i).cloned();
            }
            // Speculative decode for the in-process llama.cpp engine (feature-gated).
            // `--spec-type draft-mtp` uses the model's embedded MTP head (no draft
            // model); `--spec-draft-model <path>` supplies a separate draft GGUF.
            #[cfg(feature = "llamacpp")]
            "--spec-type" => {
                i += 1;
                if let Some(v) = rest.get(i) {
                    cfg.spec_type = Some(v.clone());
                }
            }
            #[cfg(feature = "llamacpp")]
            "--spec-draft-model" => {
                i += 1;
                if let Some(v) = rest.get(i) {
                    cfg.draft_model = Some(v.clone());
                }
            }
            "--warm-weights" => cfg.warm = true,
            "--cors" => { /* CORS is always sent (see http.rs) */ }
            "-h" | "--help" => {
                eprintln!(
                    "usage: ds4-server [--engine optimized|reference] -m MODEL [--host H] \
                     [--port P] [-c CTX] [--raw-cap N] [--cors] [--warm-weights]\n  \
                     ds4-server --config run.json   (LaunchAgent dynamic config)\n  \
                     ds4-server --bridge http://127.0.0.1:8080 [--host H] [--port P]\n  \
                     --bridge URL        serve OpenAI AND Anthropic APIs in front of a LOCAL\n  \
                     \u{20}                   llama-server (loopback only; no model is loaded here)\n  \
                     --engine optimized  (default) our pure-Rust Metal engine\n  \
                     --engine reference  antirez glm52 C engine (its own flags follow)\n  \
                     --spec-type T       llama.cpp speculative decode (e.g. draft-mtp)\n  \
                     --spec-draft-model P  separate draft GGUF (omit for draft-mtp embedded head)\n  \
                     --count-tokens JSON  print the chat-templated token count for\n  \
                     \u{20}                    a JSON messages array and exit (needs -m)\n  \
                     --version, -V       print the engine version and exit"
                );
                return;
            }
            other => {
                eprintln!("ds4-server: ignoring unrecognized arg `{other}`");
                if other.starts_with('-')
                    && rest
                        .get(i + 1)
                        .map(|s| !s.starts_with('-'))
                        .unwrap_or(false)
                {
                    i += 1;
                }
            }
        }
        i += 1;
    }

    // COUNT-TOKENS MODE: print how many tokens the chat-templated prompt becomes, then exit.
    //
    // Exists because prompt_tokens only ever reaches a client in a `usage` block, and
    // antirez's C engine (`--engine reference`, which serves GLM) emits none — the app then
    // showed `prefill = 0 / TTFT = 0.00 tok/s`, which reads as "infinitely slow" when the
    // truth is "unknown". The app cannot compute it in-process either: it links ds4_app_ffi
    // with --no-default-features (deliberately, so the engine is not duplicated into the GUI),
    // which selects a stub returning -1.
    //
    // A one-shot subprocess is the only place the answer is BOTH cheap and correct: this
    // binary already has the tokenizer, template and arch dispatch the server itself uses, so
    // the count is the one the engine would actually prefill. Asking a running server over
    // HTTP cannot work here -- under `--engine reference` our router never runs, and his
    // server has no count endpoint at all.
    //
    // Reads GGUF METADATA ONLY (GgufFile::open + Vocab::from_gguf); no weights are mapped, no
    // GPU is touched, so it is milliseconds even against a 200 GB model.
    if let Some(json) = count_tokens_json {
        if cfg.model.is_empty() {
            eprintln!("ds4-server: --count-tokens also needs -m <model.gguf>");
            std::process::exit(2);
        }
        #[derive(serde::Deserialize)]
        struct M {
            role: String,
            content: String,
        }
        let msgs: Vec<M> = match serde_json::from_str(&json) {
            Ok(v) => v,
            Err(e) => {
                eprintln!(
                    "ds4-server: --count-tokens expects [{{\"role\":..,\"content\":..}}]: {e}"
                );
                std::process::exit(2);
            }
        };
        let pairs: Vec<(String, String)> = msgs.into_iter().map(|m| (m.role, m.content)).collect();
        match ds4_server::count_prompt_tokens(
            &cfg.model,
            &pairs,
            ds4_engine::tokenizer::ThinkMode::None,
        ) {
            // Bare integer on stdout: the caller is a program, not a person.
            Ok(n) => {
                println!("{n}");
                return;
            }
            Err(e) => {
                eprintln!("ds4-server: count failed: {e}");
                std::process::exit(1);
            }
        }
    }

    // BRIDGE MODE: no weights here, so -m is not required and netguard must NOT engage --
    // a proxy that cannot connect() is a proxy that cannot work. The upstream is verified
    // loopback at STARTUP, so a misconfigured bridge never begins serving.
    if let Some(url) = bridge {
        let up = match ds4_server::bridge::parse_upstream(&url) {
            Ok(u) => u,
            Err(e) => {
                eprintln!("ds4-server: {e}");
                std::process::exit(2);
            }
        };
        if let Err(e) = ds4_server::bridge::run(&cfg.host, cfg.port, up) {
            eprintln!("ds4-server: bridge failed: {e}");
            std::process::exit(1);
        }
        return;
    }

    if cfg.model.is_empty() {
        eprintln!("ds4-server: error — -m/--model <path-to-gguf> is required");
        std::process::exit(2);
    }

    // Standalone binary: this process is the engine and nothing else, so lock it out of
    // the network for good. The in-process (FFI) path deliberately does NOT — it would
    // take the app's model downloader with it.
    cfg.net_guard = true;
    if let Err(e) = ds4_server::run(cfg) {
        eprintln!("{e}");
        std::process::exit(1);
    }
}

/// Regression: `raw_cap: 0` is a "use the default" sentinel, not a real cap.
///
/// Pinned by d8ca763c1. The app publishes `rawCap = 0` meaning "engine default (128)".
/// The subprocess path dropped the flag for 0, but the CONFIG path emitted
/// `--raw-cap 0`, which became `cfg.raw_cap = Some(0)` and then `0.max(1) = 1` — a KV
/// ring ONE row deep. DeepSeek-V4-Flash's latent-KV path produced word-salad on the MAS
/// LaunchAgent; Qwen never touches raw_cap, which is why it looked model-specific.
#[cfg(test)]
mod raw_cap_sentinel_regression {
    use super::apply_config_file;

    fn args_for(config_json: &str) -> Vec<String> {
        let dir = std::env::temp_dir().join(format!(
            "ds4-rawcap-test-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("config.json");
        std::fs::write(&path, config_json).unwrap();
        let mut engine = "optimized".to_string();
        let out = apply_config_file(path.to_str().unwrap(), &mut engine, false)
            .expect("config should parse");
        std::fs::remove_file(&path).ok();
        out
    }

    #[test]
    fn raw_cap_zero_emits_no_flag() {
        // THE regression: pre-fix this produced ["--raw-cap", "0"].
        let args =
            args_for(r#"{"model":"/nonexistent/model.gguf","engine":"optimized","raw_cap":0}"#);
        assert!(
            !args.iter().any(|a| a == "--raw-cap"),
            "raw_cap:0 means 'use the default'; emitting the flag clamps the KV ring \
                 to one row. Got: {args:?}"
        );
    }

    #[test]
    fn a_real_raw_cap_is_still_passed_through() {
        // The fix must not silence a genuine cap — that would be the opposite bug.
        let args =
            args_for(r#"{"model":"/nonexistent/model.gguf","engine":"optimized","raw_cap":128}"#);
        let i = args
            .iter()
            .position(|a| a == "--raw-cap")
            .expect("a non-zero raw_cap must still be forwarded");
        assert_eq!(args[i + 1], "128");
    }

    #[test]
    fn an_absent_raw_cap_emits_no_flag() {
        let args = args_for(r#"{"model":"/nonexistent/model.gguf","engine":"optimized"}"#);
        assert!(!args.iter().any(|a| a == "--raw-cap"));
    }
}
