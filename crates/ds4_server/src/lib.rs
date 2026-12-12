//! `ds4_server` as a **library**: the same OpenAI/Anthropic-compatible HTTP
//! server that `ds4-server` (the binary) runs, exposed as `run(Config)` so it
//! can be driven **in-process** from another host (e.g. the macOS
//! `Ds4LocalLLM.app` via `ds4_app_ffi`) without spawning a subprocess.
//!
//! The binary (`main.rs`) is now a thin CLI wrapper that parses argv into a
//! [`Config`] and calls [`run`]. All request handling lives here.

pub mod anthropic;
pub mod backend;
pub mod bridge;
pub mod gen;
pub mod http;
#[cfg(feature = "llamacpp")]
pub mod llamacpp;
mod netguard;
pub mod openai;
pub mod responses;
pub mod tools_dsml;

use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use backend::AnyRunner;
use ds4_engine::gguf::GgufFile;
use ds4_engine::tokenizer::{SpecialTokens, Vocab};
use serde_json::{json, Value};

use gen::{generate, GenEvent};

/// Fallback when the id has not been resolved yet (no model loaded).
pub const MODEL_ID_FALLBACK: &str = "deepseek-v4-flash";

static MODEL_ID_CELL: std::sync::OnceLock<String> = std::sync::OnceLock::new();

/// The id this server answers with, everywhere: `/v1/models`, and the `model`
/// field of every chat/anthropic/responses reply.
///
/// This used to be a CONSTANT, which meant the server claimed to be
/// deepseek-v4-flash whatever GGUF was actually loaded — serve Qwen3-4B and
/// `/v1/models` still said deepseek-v4-flash, and so did every wired agent's
/// UI. That made the id useless for telling which model you were talking to,
/// and actively misleading: it is the one field a client has to identify the
/// model, and it was wrong for every model but one.
pub fn model_id() -> &'static str {
    MODEL_ID_CELL
        .get()
        .map(String::as_str)
        .unwrap_or(MODEL_ID_FALLBACK)
}

/// Derive the served id from the loaded weights' filename, once.
///
/// The file stem is the honest, unambiguous choice: it is what the user picked,
/// it distinguishes quantisations (a q2_k and a q8_0 of the same model do not
/// behave alike), and it needs no metadata parsing that could fail. Lowercased
/// and reduced to `[a-z0-9._-]` so it is safe to paste into a config file.
pub fn set_model_id_from_path(path: &str) {
    let stem = std::path::Path::new(path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(MODEL_ID_FALLBACK);
    let id: String = stem
        .chars()
        .map(|c| {
            let c = c.to_ascii_lowercase();
            if c.is_ascii_alphanumeric() || c == '.' || c == '_' || c == '-' {
                c
            } else {
                '-'
            }
        })
        .collect();
    let id = id.trim_matches('-').to_string();
    let _ = MODEL_ID_CELL.set(if id.is_empty() {
        MODEL_ID_FALLBACK.to_string()
    } else {
        id
    });
}

/// Cadence for SSE keepalive comments during the silent prefill window. The
/// macOS app's URLSession idle timeout is 900 s, so ping well under it. Set
/// `DS4_SSE_KEEPALIVE_SECS=0` to disable.
fn sse_keepalive_interval() -> Option<std::time::Duration> {
    let secs = std::env::var("DS4_SSE_KEEPALIVE_SECS")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(15);
    (secs > 0).then(|| std::time::Duration::from_secs(secs))
}

/// Default `min_p` when the client does not send one.
///
/// min-p drops any token scoring below this fraction of the top token's
/// probability. antirez's report on Laguna S-2.1: 0.05 "recovers a lot of
/// quality … without impacting output richness in any significant way", and
/// he argues it should be the default in most inference engines. llama.cpp
/// already defaults to 0.05, so this also stops our output being worse than
/// llama.cpp's on the same weights for no reason other than an unset knob.
///
/// It cannot affect a deterministic run: `sample()` returns argmax whenever
/// `temperature <= 0`, before min-p is consulted at all.
///
/// `DS4_MIN_P` overrides — set 0 to restore pure softmax sampling. Worth
/// knowing when A/B-ing against antirez's own binary: if his build does not
/// default min-p too, this is a difference between the two samplers and the
/// comparison needs `DS4_MIN_P=0` to stay honest.
pub(crate) fn default_min_p() -> f32 {
    std::env::var("DS4_MIN_P")
        .ok()
        .and_then(|s| s.trim().parse::<f32>().ok())
        .filter(|v| (0.0..1.0).contains(v))
        .unwrap_or(0.05)
}

/// Server configuration (CLI flags or FFI struct map onto this 1:1).
#[derive(Clone, Debug)]
pub struct Config {
    pub model: String,
    pub host: String,
    pub port: u16,
    pub ctx: u32,
    /// raw-attention (SWA) window. `None` → resolve from `$DS4_RAW_CAP` else
    /// `DS4_N_SWA` (128). Clamped to `ctx`.
    pub raw_cap: Option<u32>,
    pub warm: bool,
    /// Which engine to serve with: "optimized" (default, our Metal engine), or "llamacpp"
    /// (in-process llama.cpp, feature-gated). "reference" is handled earlier, in main.
    pub engine: String,
    /// Speculative-decode type for the llama.cpp engine (e.g. `"draft-mtp"`). `None`
    /// → plain decode. Only meaningful when `engine ∈ {llamacpp, llamacpp-ds4}`.
    pub spec_type: Option<String>,
    /// Separate draft-model GGUF for the general (non-self-drafting) spec case.
    /// `None` with `draft-mtp` uses the model's embedded MTP head.
    pub draft_model: Option<String>,
    /// Drop this PROCESS's network capability, irreversibly, once the listener is bound
    /// (see `netguard`). Only safe when the process is the engine and nothing else:
    /// the standalone `ds4-server` binary sets it; the FFI/in-process path (where the
    /// engine runs INSIDE Ds4LocalLLM) must NOT, or the app's model downloader dies with
    /// it. Defaults to FALSE so the dangerous case is the one you have to ask for.
    pub net_guard: bool,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            model: String::new(),
            host: "127.0.0.1".to_string(),
            port: 8000,
            ctx: 32768,
            raw_cap: None,
            warm: false,
            engine: "optimized".to_string(),
            spec_type: None,
            draft_model: None,
            net_guard: false,
        }
    }
}

const RAW_CAP_DEFAULT: u32 = 128; // = DS4_N_SWA

/// Default ceiling on a single socket write. A healthy client drains SSE frames as they
/// arrive, so a write only blocks once the peer has stopped reading AND the socket buffer has
/// filled (~312 KiB on loopback). Exceeding this therefore means the peer is gone or stuck —
/// not merely slow. Without it, one such client permanently wedges the single GPU worker.
///
/// `DS4_WRITE_TIMEOUT_SECS` overrides it: raise it for genuinely slow links, or lower it to
/// exercise the timeout in tests. 0 disables the timeout (restores the old blocking-forever
/// behaviour) — supported for diagnosis, never advisable in production.
fn write_timeout() -> Option<std::time::Duration> {
    let secs = std::env::var("DS4_WRITE_TIMEOUT_SECS")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(30);
    (secs > 0).then(|| std::time::Duration::from_secs(secs))
}

/// A handle that can ask a running [`run_with_shutdown`] server to stop, and
/// reports liveness. Cloneable + `Send`/`Sync` so the FFI/host side can hold it.
#[derive(Clone, Default)]
pub struct ServerHandle {
    shutdown: Arc<AtomicBool>,
    ready: Arc<AtomicBool>,
}

impl ServerHandle {
    pub fn new() -> Self {
        ServerHandle::default()
    }
    /// Request shutdown. The accept loop notices on its next poll iteration.
    pub fn stop(&self) {
        self.shutdown.store(true, Ordering::SeqCst);
    }
    /// True once the model is loaded and the socket is bound + listening.
    pub fn is_ready(&self) -> bool {
        self.ready.load(Ordering::SeqCst)
    }
    fn should_stop(&self) -> bool {
        self.shutdown.load(Ordering::SeqCst)
    }
}

/// Run the server until the process ends (used by the CLI binary).
pub fn run(cfg: Config) -> anyhow::Result<()> {
    run_with_shutdown(cfg, ServerHandle::new())
}

/// Run the server, honoring `handle.stop()` for cooperative shutdown. Blocks the
/// calling thread (host runs this on a dedicated background thread). The Metal
/// runner is `!Send`, so it is created and used entirely on **this** thread.
/// The GGUF file that carries the tokenizer metadata.
///
/// A split export is a directory of shards (or any one shard path); the
/// vocabulary and special-token metadata live in the first shard, not in the
/// directory. `GgufFile::open(directory)` fails, so resolve the first shard
/// before opening the tokenizer.
fn tokenizer_gguf_path(model: &str) -> std::path::PathBuf {
    let path = std::path::Path::new(model);
    if path.is_dir() {
        let mut shards: Vec<std::path::PathBuf> = std::fs::read_dir(path)
            .into_iter()
            .flatten()
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|e| e == "gguf"))
            .collect();
        shards.sort();
        return shards.into_iter().next().unwrap_or_else(|| path.to_path_buf());
    }
    ds4_engine::glm5_stream::discover_shards(path)
        .ok()
        .and_then(|v| v.into_iter().next())
        .unwrap_or_else(|| path.to_path_buf())
}

pub fn run_with_shutdown(cfg: Config, handle: ServerHandle) -> anyhow::Result<()> {
    let model = cfg.model.clone();
    if model.is_empty() {
        anyhow::bail!("ds4-server: -m/--model <path-to-gguf> is required");
    }
    // SSD-streaming pread fast path re-opens the GGUF by path.
    std::env::set_var("DS4_GGUF_PATH", &model);

    // KV PREFIX REUSE, default-on IN THE SERVER ONLY.
    //
    // The engine keeps this opt-in because it requires SERIALISED sessions: the GPU K/V rings
    // are shared across sessions, so a prompt reusing a resident prefix must be sure nothing
    // else clobbered it. This server satisfies that — the acceptor thread only parses
    // connections, and ALL inference runs on the single GPU worker loop below, one job at a
    // time. That is the guarantee the engine cannot assume about an arbitrary caller, which is
    // why the default is set here rather than in ds4_metal.
    //
    // Worth 6.06x on a prompt that extends the previous one (bit-identical), and Claude Code
    // traffic measured 78-98% of each prompt as a prefix of the one before.
    //
    // An explicit DS4_KV_REUSE=0 still wins — this only supplies the default.
    if std::env::var_os("DS4_KV_REUSE").is_none() {
        std::env::set_var("DS4_KV_REUSE", "1");
        eprintln!(
            "ds4-server: KV prefix reuse ENABLED (single GPU worker serialises sessions; \
             DS4_KV_REUSE=0 to disable)"
        );
    }

    let raw_cap = cfg
        .raw_cap
        .or_else(|| {
            std::env::var("DS4_RAW_CAP")
                .ok()
                .and_then(|s| s.parse().ok())
        })
        .unwrap_or(RAW_CAP_DEFAULT)
        .min(cfg.ctx)
        .max(1);
    eprintln!(
        "ds4-server: loading {model} (ctx={}, raw_cap={raw_cap}, warm={}) …",
        cfg.ctx, cfg.warm
    );
    // Resolve the id we will answer with BEFORE anything can serve a request,
    // so /v1/models and every reply name the weights actually loaded.
    set_model_id_from_path(&model);
    // Engine selection wins over arch dispatch: `--engine llamacpp` runs the model on the
    // in-process llama.cpp engine whatever its arch; otherwise arch-dispatch (GLM / Qwen /
    // DeepSeek-V4). `--engine reference` never reaches here (handled in main).
    #[cfg(feature = "llamacpp")]
    let mut runner = if cfg.engine == "llamacpp" || cfg.engine == "llamacpp-ds4" {
        AnyRunner::open_llama(
            Path::new(&model),
            cfg.ctx,
            cfg.spec_type.clone(),
            cfg.draft_model.clone(),
        )
        .map_err(|e| anyhow::anyhow!("ds4-server: llama.cpp model load failed: {e:#}"))?
    } else {
        AnyRunner::open(Path::new(&model), raw_cap, cfg.ctx)
            .map_err(|e| anyhow::anyhow!("ds4-server: model load failed: {e:#}"))?
    };
    #[cfg(not(feature = "llamacpp"))]
    let mut runner = AnyRunner::open(Path::new(&model), raw_cap, cfg.ctx)
        .map_err(|e| anyhow::anyhow!("ds4-server: model load failed: {e:#}"))?;
    // Tokenizer source is format-dependent: GGUF-embedded vocab, or (for a
    // safetensors model) the sibling tokenizer.json — both yield an identical
    // `Vocab` (verified byte-equal), so the rest of the pipeline is unchanged.
    let vocab = {
        #[cfg(feature = "metal")]
        if matches!(runner, AnyRunner::Bf16(_)) {
            let dir = backend::safetensors_dir(Path::new(&model))
                .ok_or_else(|| anyhow::anyhow!("ds4-server: safetensors dir not found: {model}"))?;
            backend::vocab_from_tokenizer_json(&dir)
                .map_err(|e| anyhow::anyhow!("ds4-server: tokenizer.json: {e}"))?
        } else {
            let tokenizer_path = tokenizer_gguf_path(&model);
            let gguf = GgufFile::open(&tokenizer_path)
                .map_err(|e| anyhow::anyhow!("ds4-server: gguf metadata: {e}"))?;
            Vocab::from_gguf(&gguf).map_err(|e| anyhow::anyhow!("ds4-server: tokenizer: {e}"))?
        }
        #[cfg(not(feature = "metal"))]
        {
            let tokenizer_path = tokenizer_gguf_path(&model);
            let gguf = GgufFile::open(&tokenizer_path)
                .map_err(|e| anyhow::anyhow!("ds4-server: gguf metadata: {e}"))?;
            Vocab::from_gguf(&gguf).map_err(|e| anyhow::anyhow!("ds4-server: tokenizer: {e}"))?
        }
    };
    // Special tokens differ by architecture (GLM markers vs DeepSeek markers).
    let st = match &runner {
        AnyRunner::Ds(_) => vocab.special_tokens(),
        // V4.1 is a DeepSeek model and uses the DeepSeek markers, like Ds above.
        #[cfg(feature = "metal")]
        AnyRunner::Ds41(_) => vocab.special_tokens(),
        #[cfg(feature = "metal")]
        AnyRunner::Glm(_) => vocab.special_tokens_glm(),
        #[cfg(feature = "metal")]
        // Laguna has its OWN specials. Routing it through the GLM builder made the
        // engine EXIT before binding — special_tokens_glm resolves markers by STRING
        // (<|user|>, <|assistant|>), a laguna vocab has none, and its assert fires as
        // "GLM vocab missing required special token: eos". The model is fine: the GGUF
        // declares tokenizer.ggml.eos_token_id = 2 under general.architecture = laguna.
        AnyRunner::Laguna(_) => vocab.special_tokens_laguna(),
        #[cfg(feature = "metal")]
        AnyRunner::Qwen(_) => vocab.special_tokens_qwen(),
        #[cfg(feature = "metal")]
        AnyRunner::Inkling(_) => vocab.special_tokens_inkling2(),
        #[cfg(feature = "metal")]
        AnyRunner::Bf16(_) => vocab.special_tokens_qwen(),
        // llama.cpp currently serves Qwen-family models here (Qwen3.6, Qwen3) → Qwen markers.
        #[cfg(feature = "llamacpp")]
        AnyRunner::Llama(_) => vocab.special_tokens_qwen(),
    }
    .map_err(|e| anyhow::anyhow!("ds4-server: special tokens: {e}"))?;
    // warm-up + lean-free are DeepSeek-engine specific; the GLM engine manages its
    // own residency (per-expert no-copy) and has no dead-f32 duplicates.
    if cfg.warm {
        if let AnyRunner::Ds(r) = &mut runner {
            let g = r.dispatcher.warm_up_expert_pages();
            eprintln!(
                "ds4-server: warmed {:.2} GB of expert pages",
                g as f64 / 1e9
            );
        }
    }
    let lean = std::env::var("DS4_LEAN_WEIGHTS")
        .map(|v| v != "0")
        .unwrap_or(true);
    if lean {
        if let AnyRunner::Ds(r) = &mut runner {
            let freed = r.free_dead_f32_weights();
            if freed > 0 {
                eprintln!(
                    "ds4-server: freed {:.2} GB of dead f32 weight duplicates",
                    freed as f64 / 1e9
                );
            }
        }
    }
    eprintln!(
        "ds4-server: model ready (vocab={}, eos={})",
        vocab.n_vocab(),
        st.eos
    );

    // A PREVIOUS LISTENER'S SOCKET CAN LINGER IN TIME_WAIT. A bench that kills
    // its holder then starts us loses the bind race (EADDRINUSE) and the round
    // reads no line -- measured 2026-12-04: the v41-prefill re-measurement
    // burned 490 s and the wrapper's server never bound, its log 8 minutes old.
    // Retry for up to 5 s rather than losing the measurement; the port is ours
    // or it is not, and 5 s is longer than any TIME_WAIT we create.
    let mut attempt = 0u32;
    let listener = loop {
        match TcpListener::bind((cfg.host.as_str(), cfg.port)) {
            Ok(l) => break l,
            Err(e) if attempt < 5 => {
                attempt += 1;
                eprintln!("ds4-server: bind {}:{} busy ({e}); retry {attempt}/5",
                    cfg.host, cfg.port);
                std::thread::sleep(std::time::Duration::from_secs(1));
            }
            Err(e) => {
                return Err(anyhow::anyhow!(
                    "ds4-server: bind {}:{}: {e}", cfg.host, cfg.port))
            }
        }
    };
    // Non-blocking accept so the worker loop can poll the shutdown flag.
    listener.set_nonblocking(true).ok();

    // NETWORK GUARD — drop this process's ability to reach the network, forever.
    //
    // Placed HERE on purpose: after `bind` (a pre-bound listener keeps accepting; only
    // OUTBOUND dies) and before a single request is served. This process holds the
    // weights, the KV cache and every prompt, so making it structurally incapable of
    // phoning home is the strongest form of "your prompts never leave this Mac" —
    // enforced by the kernel, not promised by us, and impossible to undo from any
    // later code path. See `netguard` for the measurements and the SSH scope.
    // Published to /health so the app can SHOW the guard rather than assert it: the UI
    // reports what the ENGINE says about itself, and the engine only says true after
    // probing an outbound connect and getting EPERM (see netguard::engage).
    netguard::set_engaged(if cfg.net_guard {
        netguard::engage()
    } else {
        // In-process (FFI) path: the app owns this process and needs network for model
        // downloads. Sandboxing here would kill them. Say so rather than silently
        // reporting "not locked" — the difference between "cannot leak" and "we did not
        // lock this process" is exactly what the UI must not blur.
        eprintln!(
            "ds4-server: network guard NOT engaged (in-process engine) — this process shares the app's network access"
        );
        false
    });
    eprintln!(
        "ds4-server: listening on http://{}:{}  (model id: {})",
        cfg.host,
        cfg.port,
        model_id()
    );
    handle.ready.store(true, Ordering::SeqCst);

    let (tx, rx) = std::sync::mpsc::channel::<Job>();
    // How many jobs are waiting for (or holding) the GPU. Used only to decide whether a new
    // streaming request must be told "you are queued" up front.
    let queued = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    // Acceptor thread: poll-accept under the shutdown flag, hand connections to
    // per-conn parser threads (which answer health/discovery directly and
    // forward inference to this worker thread).
    let accept_handle = handle.clone();
    let accept_queued = queued.clone(); // the worker keeps its own handle to decrement
    let acceptor = std::thread::spawn(move || {
        loop {
            if accept_handle.should_stop() {
                break;
            }
            match listener.accept() {
                Ok((stream, _addr)) => {
                    stream.set_nonblocking(false).ok();
                    // A write to a peer that vanished mid-request would otherwise block
                    // FOREVER (no SO_SNDTIMEO by default). That wedged the single GPU
                    // worker: it sat at 0% CPU inside serve_inference, never returned, and
                    // every later request queued behind it — the server was poisoned until
                    // restarted. With a timeout the write fails, the request aborts, and the
                    // worker moves on. Also un-wedges the keepalive pinger, whose blocked
                    // write would hang KeepAlive::stop()'s join on the worker thread.
                    stream.set_write_timeout(write_timeout()).ok();
                    let tx = tx.clone();
                    let q = accept_queued.clone();
                    std::thread::spawn(move || parse_conn(stream, tx, q));
                }
                Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    std::thread::sleep(std::time::Duration::from_millis(20));
                }
                Err(e) => eprintln!("ds4-server: accept error: {e}"),
            }
        }
    });

    // Worker loop: process inference serially on this (Metal) thread. Poll the
    // channel with a timeout so shutdown is observed even when idle.
    // CRSI round 8 (`DS4_V41_SERVE_BATCH=1`): streaming /v1/completions jobs that
    // arrive together are decoded in one shared pass. After the first such job the
    // worker waits up to `DS4_V41_SERVE_BATCH_WAIT_MS` (default 500) for up to three
    // more; anything else that arrives meanwhile is kept, in order, for after.
    let serve_batch = std::env::var("DS4_V41_SERVE_BATCH").as_deref() == Ok("1");
    let gather = std::time::Duration::from_millis(
        std::env::var("DS4_V41_SERVE_BATCH_WAIT_MS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(500),
    );
    let mut pending: std::collections::VecDeque<Job> = std::collections::VecDeque::new();
    loop {
        if handle.should_stop() {
            break;
        }
        let next = match pending.pop_front() {
            Some(j) => Ok(j),
            None => rx.recv_timeout(std::time::Duration::from_millis(100)),
        };
        match next {
            Ok(mut job) => {
                #[cfg(feature = "metal")]
                {
                    if let (true, AnyRunner::Ds41(r)) = (serve_batch, &runner) {
                        if is_stream_completion(&job.req) {
                            let mut batch = vec![job];
                            let deadline = std::time::Instant::now() + gather;
                            while batch.len() < 4 {
                                let now = std::time::Instant::now();
                                if now >= deadline {
                                    break;
                                }
                                match rx.recv_timeout(deadline - now) {
                                    Ok(j) if is_stream_completion(&j.req) => batch.push(j),
                                    Ok(j) => pending.push_back(j),
                                    Err(_) => break,
                                }
                            }
                            if batch.len() > 1 {
                                let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                    serve_completions_batch(batch, r, &vocab, &st, cfg.ctx)
                                }));
                                if r.is_err() {
                                    eprintln!("ds4-server: a batched request PANICKED -- connections dropped, server still serving");
                                }
                                continue;
                            }
                            job = batch.pop().expect("one job");
                        }
                    }
                }
                // Stop the queue pinger BEFORE any real output: KeepAlive::stop joins its
                // thread, so the two can never interleave writes on the same socket.
                if let Some(ka) = job.ka.as_mut() {
                    ka.stop();
                }
                // A panic here used to be fatal to the WHOLE SERVER, not just this request:
                // this is the single GPU worker, so an unwind killed the loop permanently.
                // The server then sat at 0% CPU with no connections while every later
                // request got a 429 forever (the dead job's queue slot was never released),
                // which reads as a hang rather than a crash — the reported wedge signature
                // exactly. Isolate the request instead: one bad prompt must not take the
                // server down. The slot is freed by QueueSlot::drop during the unwind.
                let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    serve_inference(
                        &mut job.stream,
                        &job.req,
                        &runner,
                        &vocab,
                        &st,
                        cfg.ctx,
                        job.sse_open,
                    )
                }));
                drop(job); // frees the queue slot (QueueSlot::drop)
                match r {
                    Ok(Ok(())) => {}
                    Ok(Err(e)) => eprintln!("ds4-server: connection error: {e}"),
                    Err(_) => eprintln!(
                        "ds4-server: request PANICKED — connection dropped, server still serving"
                    ),
                }
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }
    let _ = acceptor.join();
    eprintln!("ds4-server: stopped");
    Ok(())
}

/// A streaming `/v1/completions` request: the one shape the batched worker serves.
fn is_stream_completion(req: &http::Request) -> bool {
    req.method == "POST"
        && req.path == "/v1/completions"
        && serde_json::from_slice::<Value>(&req.body)
            .ok()
            .and_then(|v| v.get("stream").and_then(|b| b.as_bool()))
            .unwrap_or(false)
}

/// Serve streaming completions together through `generate_ds41_batch`. Each job
/// keeps its own socket and SSE framing, written exactly as `handle_completions`
/// writes it. No keepalive pinger runs during the batch's prefill: every client of
/// this path must tolerate a silent prefill of up to N prompts.
#[cfg(feature = "metal")]
fn serve_completions_batch(
    jobs: Vec<Job>,
    runner: &crate::backend::V41DecodeRunner,
    vocab: &Vocab,
    st: &SpecialTokens,
    ctx: u32,
) {
    let mut reqs = Vec::with_capacity(jobs.len());
    let mut live: Vec<Job> = Vec::with_capacity(jobs.len());
    for mut job in jobs {
        if let Some(ka) = job.ka.as_mut() {
            ka.stop();
        }
        let parsed = serde_json::from_slice::<Value>(&job.req.body)
            .map_err(|e| format!("invalid JSON: {e}"))
            .and_then(|v| openai::parse_completion_request(&v, ctx));
        match parsed {
            Ok((g, _)) => {
                if !job.sse_open && http::write_sse_headers(&mut job.stream).is_err() {
                    continue;
                }
                reqs.push(g);
                live.push(job);
            }
            Err(e) => {
                let _ = http::write_json(&mut job.stream, 400, &err_body(&e));
            }
        }
    }
    if live.is_empty() {
        return;
    }
    let mut emits: Vec<_> = live
        .iter_mut()
        .map(|job| {
            let id = openai::gen_id();
            let created = openai::now_secs();
            let stream = &mut job.stream;
            move |ev: GenEvent| -> std::io::Result<()> {
                match ev {
                    GenEvent::Content(t) => http::write_sse_data(
                        stream,
                        &openai::text_completion_chunk(&id, created, model_id(), &t, None),
                    ),
                    GenEvent::Done { finish_reason, .. } => {
                        http::write_sse_data(
                            stream,
                            &openai::text_completion_chunk(&id, created, model_id(), "", Some(&finish_reason)),
                        )?;
                        http::write_sse_data(stream, "[DONE]")
                    }
                    GenEvent::Error(e) => {
                        http::write_sse_data(stream, &err_body(&e))?;
                        http::write_sse_data(stream, "[DONE]")
                    }
                    _ => Ok(()),
                }
            }
        })
        .collect();
    let results = crate::gen::generate_ds41_batch(runner, vocab, st, &reqs, &mut emits);
    for (i, r) in results.iter().enumerate() {
        if let Err(e) = r {
            eprintln!("ds4-server: batched request {i}: connection error: {e}");
        }
    }
}

fn err_body(msg: &str) -> String {
    json!({ "error": { "message": msg } }).to_string()
}

/// Anthropic-shaped 429 body. `error.type` is what a client switches on to decide the
/// failure is retryable, so it must be `rate_limit_error` and not a bare message.
fn busy_body(secs: u64) -> String {
    json!({
        "type": "error",
        "error": {
            "type": "rate_limit_error",
            "message": format!(
                "the local model is serving another request (one GPU, one request at a time); retry in {secs}s"
            )
        }
    })
    .to_string()
}

/// How long to tell the caller to wait. A HEURISTIC: we cannot know how long the requests
/// ahead will take (it depends on model size, prompt length, and how many tokens they
/// generate), so this scales with queue depth and stays small enough that a short job is
/// retried promptly. The SDK applies its own exponential backoff on repeated 429s, so
/// under-estimating costs an extra round trip rather than failing.
fn retry_after_secs(ahead: usize) -> u64 {
    ((ahead as u64) * 5).clamp(1, 60)
}

/// One queued unit of GPU work.
///
/// The GPU session is single-threaded, so inference MUST serialize — but a client waiting
/// its turn used to hear nothing at all, and Claude Code (which fires two /v1/messages
/// concurrently: a small call plus the big agent call) would sit on a silent socket until it
/// gave up. So when a STREAMING request has to wait, we open its SSE response immediately and
/// ping it until its turn comes. The client learns straight away that it is connected and
/// being served, and its idle-read timer keeps resetting.
/// Releases the queue slot on **every** exit path — early return, error, or drop — including
/// the `tx.send` failure path where the Job comes back inside the error. The counter used to
/// be decremented only after `serve_inference` returned, so any path that did not reach that
/// line leaked a slot and left later requests seeing a phantom queue.
struct QueueSlot(std::sync::Arc<std::sync::atomic::AtomicUsize>);

impl Drop for QueueSlot {
    fn drop(&mut self) {
        self.0.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
    }
}

struct Job {
    req: http::Request,
    stream: TcpStream,
    /// Pings a QUEUED client. Stopped before any real output is written.
    ka: Option<http::KeepAlive>,
    /// SSE headers were already sent while queued — handlers must not send them again.
    sse_open: bool,
    /// Held for the job's lifetime; dropping it frees the queue slot.
    _slot: QueueSlot,
}

/// True when this request will produce an SSE stream, so it is safe to open the response
/// early. Non-streaming requests must NOT be pre-opened: their reply is a single JSON body
/// (possibly a 4xx), which we could no longer send after committing to 200 text/event-stream.
fn wants_sse(req: &http::Request) -> bool {
    if req.method != "POST" {
        return false;
    }
    matches!(
        req.path.as_str(),
        "/v1/messages" | "/v1/chat/completions" | "/v1/responses" | "/v1/completions"
    ) && serde_json::from_slice::<Value>(&req.body)
        .ok()
        .and_then(|v| v.get("stream").and_then(|b| b.as_bool()))
        .unwrap_or(false)
}

fn parse_conn(
    mut stream: TcpStream,
    tx: std::sync::mpsc::Sender<Job>,
    queued: std::sync::Arc<std::sync::atomic::AtomicUsize>,
) {
    let req = match http::read_request(&stream) {
        Ok(Some(r)) => r,
        _ => return,
    };
    let handled = match (req.method.as_str(), req.path.as_str()) {
        ("OPTIONS", _) => Some(http::write_no_content(&mut stream)),
        ("GET", "/v1/models") => Some(http::write_json(
            &mut stream,
            200,
            &openai::models_json(model_id()),
        )),
        ("GET", p) if p.starts_with("/v1/models/") => Some(http::write_json(
            &mut stream,
            200,
            &openai::model_json(model_id()),
        )),
        // Graceful shutdown, so the app can stop/restart the engine WITHOUT
        // unregistering its LaunchAgent.
        //
        // unregister() used to be the app's only way to stop us, and it also
        // destroys the agent's Background Task Management approval: the record is
        // torn down and the one register() recreates comes back `disabled`, so the
        // user's "Allow in the Background" switch is silently undone and launchd
        // then refuses to run us at all. Observed at Generation 274 on an M1 Ultra
        // — 274 unregister/register rounds, the approval reset every single time,
        // and no model would load.
        //
        // Exit CODE carries the intent, which is what lets the agent stay
        // registered forever (see the plist's KeepAlive/SuccessfulExit=false):
        //   ?reload=1 -> exit(1) "failure" -> launchd relaunches us, and we re-read
        //                engine-run.json, which is how a model switch happens now.
        //   otherwise -> exit(0) clean    -> launchd leaves us down.
        //
        // Loopback-only: the listener is bound to 127.0.0.1 and the process holds no
        // outbound network capability, but check the peer anyway — an exit(0) any
        // caller could trigger is a denial-of-service on the local user's engine.
        ("POST", "/shutdown") => {
            let peer_is_loopback = stream
                .peer_addr()
                .map(|a| a.ip().is_loopback())
                .unwrap_or(false);
            if !peer_is_loopback {
                Some(http::write_json(&mut stream, 403, r#"{"error":"loopback only"}"#))
            } else {
                // Intent comes from the BODY, not a query string: `route_path()`
                // strips `?query` before routing, so a `?reload=1` arm would be dead
                // code that silently always took the exit(0) path. Caught by
                // exercising it — the endpoint answered `"reload":false` for a
                // request that asked to reload.
                let reload = serde_json::from_slice::<Value>(&req.body)
                    .ok()
                    .and_then(|v| v.get("reload").and_then(|r| r.as_bool()))
                    .unwrap_or(false);
                let body = format!(r#"{{"status":"shutting down","reload":{reload}}}"#);
                let _ = http::write_json(&mut stream, 200, &body);
                // Flush to the client before the process disappears, or the app sees a
                // connection reset and cannot tell "shut down" from "crashed".
                use std::io::Write;
                let _ = stream.flush();
                let _ = stream.shutdown(std::net::Shutdown::Both);
                eprintln!(
                    "ds4-server: shutdown requested (reload={reload}) — exiting {}",
                    if reload { 1 } else { 0 }
                );
                std::process::exit(if reload { 1 } else { 0 });
            }
        }
        // Health endpoint — answered without the worker so it never head-of-line
        // blocks behind a decode. Used by the app's status poller.
        ("GET", "/health") | ("GET", "/healthz") => Some(http::write_json(
            &mut stream,
            200,
            &json!({
                "status": "ok",
                "model": model_id(),
                // true => this process CANNOT open any outbound connection (kernel-enforced,
                // irreversible). Verifiable independently: lsof -i -a -p <pid>.
                "network_locked": netguard::is_engaged(),
            })
            .to_string(),
        )),
        _ => None, // inference → worker
    };
    match handled {
        Some(Ok(())) => {}
        Some(Err(e)) => eprintln!("ds4-server: connection error: {e}"),
        None => {
            // Claim a queue slot. If anyone is ahead of us the GPU is busy, so a streaming
            // client would otherwise wait on a silent socket — open its SSE response now and
            // ping until its turn. Non-streaming requests just queue (their reply is a single
            // JSON body we must not pre-commit).
            let ahead = queued.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            // From here on the slot is released by Drop, whatever happens.
            let slot = QueueSlot(queued.clone());
            if ahead > 0 && !wants_sse(&req) {
                // A NON-streaming request with work ahead of it. We cannot pre-announce a
                // single-JSON-body reply (opening it early commits us to 200 and makes a
                // later error impossible), so queueing it would hold the socket silently
                // until the GPU frees up — exactly the stall that looks like a hang. Refuse
                // fast with a retry hint instead: the Anthropic SDK reads `Retry-After` and
                // retries on its own, so the caller backs off rather than blocking.
                let secs = retry_after_secs(ahead);
                let _ = http::write_json_retry_after(&mut stream, 429, &busy_body(secs), secs);
                return;
            }
            let mut ka = None;
            let mut sse_open = false;
            if ahead > 0 && wants_sse(&req) {
                if http::write_sse_headers(&mut stream).is_ok() {
                    sse_open = true;
                    if let (Some(iv), Ok(sock)) = (sse_keepalive_interval(), stream.try_clone()) {
                        ka = Some(http::KeepAlive::start(sock, iv));
                    }
                }
            }
            // On send failure the Job (and its slot) comes back in the error and is dropped.
            let _ = tx.send(Job {
                req,
                stream,
                ka,
                sse_open,
                _slot: slot,
            });
        }
    }
}

fn serve_inference(
    stream: &mut TcpStream,
    req: &http::Request,
    runner: &AnyRunner,
    vocab: &Vocab,
    st: &SpecialTokens,
    ctx: u32,
    // `sse_open`: SSE headers were already written while this request sat in the queue.
    sse_open: bool,
) -> std::io::Result<()> {
    match (req.method.as_str(), req.path.as_str()) {
        ("POST", "/v1/chat/completions") => {
            handle_chat(stream, &req.body, runner, vocab, st, ctx, sse_open)
        }
        ("POST", "/v1/messages") => {
            handle_messages(stream, &req.body, runner, vocab, st, ctx, sse_open)
        }
        // Claude Code calls this for context accounting before/while it talks to us. Without
        // it the client got a 404 on every token-count — the same failure class as the
        // `?beta=true` routing bug, and equally invisible to a one-shot smoke test.
        ("POST", "/v1/messages/count_tokens") => {
            handle_count_tokens(stream, &req.body, vocab, st, ctx)
        }
        ("POST", "/v1/responses") => {
            handle_responses(stream, &req.body, runner, vocab, st, ctx, sse_open)
        }
        ("POST", "/v1/completions") => {
            handle_completions(stream, &req.body, runner, vocab, st, ctx, sse_open)
        }
        _ => {
            // Log it. A client calling a route we do not serve was previously
            // INVISIBLE: it got a 404 and we had no record, so the failure
            // surfaced only as odd behaviour in the client much later (Open
            // Cowork citing junk "Sources", suspected to be a memory index
            // built on embeddings that never worked). One line here turns that
            // class of bug into something greppable in engine.log.
            eprintln!(
                "ds4-server: 404 unknown endpoint {} {}",
                req.method, req.path
            );
            http::write_json(stream, 404, &err_body("unknown endpoint"))
        }
    }
}

fn handle_chat(
    stream: &mut TcpStream,
    body: &[u8],
    runner: &AnyRunner,
    vocab: &Vocab,
    st: &SpecialTokens,
    ctx: u32,
    sse_open: bool,
) -> std::io::Result<()> {
    let req: Value = match serde_json::from_slice(body) {
        Ok(v) => v,
        Err(e) => return http::write_json(stream, 400, &err_body(&format!("invalid JSON: {e}"))),
    };
    let (genreq, stream_mode) = match openai::parse_chat_request(&req, ctx) {
        Ok(v) => v,
        Err(e) => return http::write_json(stream, 400, &err_body(&e)),
    };
    let id = openai::gen_id();
    let created = openai::now_secs();

    if stream_mode {
        if !sse_open {
            http::write_sse_headers(stream)?;
        }
        http::write_sse_data(
            stream,
            &openai::chunk_json(
                &id,
                created,
                model_id(),
                json!({ "role": "assistant" }),
                None,
            ),
        )?;
        // Keep the socket warm while prefill runs (it streams nothing until the
        // first token). Without this a long prefill can exceed the client's idle
        // timeout and the request is aborted before any token — and thus before
        // the prefill tok/s number can ever be reported. Stops (and joins the
        // pinger) at the first event, before we write anything else.
        let mut keepalive = match sse_keepalive_interval() {
            Some(iv) => Some(http::KeepAlive::start(stream.try_clone()?, iv)),
            None => None,
        };
        let mut emit = |ev: GenEvent| -> std::io::Result<()> {
            if let Some(k) = keepalive.as_mut() {
                k.stop();
            }
            match ev {
                GenEvent::Prefilled { prompt_tokens } => http::write_sse_data(
                    stream,
                    // Early usage chunk: prompt_tokens known (prefill done),
                    // completion_tokens still 0. Lets the client show prefill
                    // tok/s as soon as the first token arrives.
                    &json!({
                        "id": id, "object": "chat.completion.chunk", "created": created,
                        "model": model_id(), "choices": [],
                        "usage": { "prompt_tokens": prompt_tokens, "completion_tokens": 0,
                                   "total_tokens": prompt_tokens }
                    })
                    .to_string(),
                ),
                GenEvent::Reasoning(t) => http::write_sse_data(
                    stream,
                    &openai::chunk_json(
                        &id,
                        created,
                        model_id(),
                        json!({ "reasoning_content": t }),
                        None,
                    ),
                ),
                GenEvent::Content(t) => http::write_sse_data(
                    stream,
                    &openai::chunk_json(&id, created, model_id(), json!({ "content": t }), None),
                ),
                GenEvent::ToolCalls(calls) => http::write_sse_data(
                    stream,
                    &openai::chunk_json(
                        &id,
                        created,
                        model_id(),
                        openai::tool_calls_delta(&calls),
                        None,
                    ),
                ),
                GenEvent::Done {
                    finish_reason,
                    prompt_tokens,
                    completion_tokens,
                } => {
                    http::write_sse_data(
                        stream,
                        &openai::chunk_json(
                            &id,
                            created,
                            model_id(),
                            json!({}),
                            Some(&finish_reason),
                        ),
                    )?;
                    // Final usage chunk (OpenAI `stream_options.include_usage` style)
                    // so streaming clients can compute prefill tok/s = prompt_tokens
                    // / TTFT. Without it, prompt_tokens never arrives → prefill 0.
                    http::write_sse_data(
                        stream,
                        &json!({
                            "id": id, "object": "chat.completion.chunk", "created": created,
                            "model": model_id(), "choices": [],
                            "usage": {
                                "prompt_tokens": prompt_tokens,
                                "completion_tokens": completion_tokens,
                                "total_tokens": prompt_tokens + completion_tokens,
                            }
                        })
                        .to_string(),
                    )?;
                    http::write_sse_data(stream, "[DONE]")
                }
                // The error frame is not a terminator: an OpenAI-style client
                // reads until `data: [DONE]`, so without it the turn ends as a
                // dropped connection and the message we just sent is discarded.
                GenEvent::Error(e) => {
                    http::write_sse_data(stream, &err_body(&e))?;
                    http::write_sse_data(stream, "[DONE]")
                }
            }
        };
        generate(runner, vocab, st, &genreq, &mut emit)
    } else {
        let c = collect(runner, vocab, st, &genreq)?;
        if let Some(e) = c.error {
            return http::write_json(stream, 500, &err_body(&e));
        }
        http::write_json(
            stream,
            200,
            &openai::final_completion_json(
                &id,
                created,
                model_id(),
                &c.content,
                &c.reasoning,
                &c.tool_calls,
                &c.finish,
                c.prompt_tokens,
                c.completion_tokens,
            ),
        )
    }
}

/// Accumulated generation result (for non-streaming responses).
#[derive(Default)]
struct Collected {
    content: String,
    reasoning: String,
    tool_calls: Vec<tools_dsml::ToolCall>,
    finish: String,
    prompt_tokens: usize,
    completion_tokens: usize,
    error: Option<String>,
}

fn collect(
    runner: &AnyRunner,
    vocab: &Vocab,
    st: &SpecialTokens,
    genreq: &gen::GenReq,
) -> std::io::Result<Collected> {
    let mut c = Collected {
        finish: "stop".to_string(),
        ..Default::default()
    };
    {
        let mut emit = |ev: GenEvent| -> std::io::Result<()> {
            match ev {
                GenEvent::Prefilled { .. } => {} // non-streaming: usage reported at Done
                GenEvent::Reasoning(t) => c.reasoning.push_str(&t),
                GenEvent::Content(t) => c.content.push_str(&t),
                GenEvent::ToolCalls(tc) => c.tool_calls = tc,
                GenEvent::Done {
                    finish_reason,
                    prompt_tokens,
                    completion_tokens,
                } => {
                    c.finish = finish_reason;
                    c.prompt_tokens = prompt_tokens;
                    c.completion_tokens = completion_tokens;
                }
                GenEvent::Error(e) => c.error = Some(e),
            }
            Ok(())
        };
        generate(runner, vocab, st, genreq, &mut emit)?;
    }
    Ok(c)
}

/// Anthropic `POST /v1/messages/count_tokens` → `{"input_tokens": N}`.
///
/// Counts with the SAME `build_chat_prompt` the generator uses, so the number is the real
/// prefill length for this model (template + tools included), not an estimate. No GPU work,
/// so it answers even while a decode is in flight elsewhere.
fn handle_count_tokens(
    stream: &mut TcpStream,
    body: &[u8],
    vocab: &Vocab,
    st: &SpecialTokens,
    ctx: u32,
) -> std::io::Result<()> {
    let req: Value = match serde_json::from_slice(body) {
        Ok(v) => v,
        Err(e) => return http::write_json(stream, 400, &err_body(&format!("invalid JSON: {e}"))),
    };
    // Reuse the /v1/messages parser so system/tools/content-block handling cannot drift.
    let (genreq, _stream_mode) = match anthropic::parse_messages_request(&req, ctx) {
        Ok(v) => v,
        Err(e) => return http::write_json(stream, 400, &err_body(&e)),
    };
    let msgs: Vec<ds4_engine::tokenizer::ChatMessage<'_>> = genreq
        .messages
        .iter()
        .map(|(r, c)| ds4_engine::tokenizer::ChatMessage {
            role: r,
            content: c,
        })
        .collect();
    let prompt = vocab.build_chat_prompt(st, &msgs, genreq.think, genreq.tools.as_deref());
    http::write_json(
        stream,
        200,
        &json!({ "input_tokens": prompt.len() }).to_string(),
    )
}

fn handle_messages(
    stream: &mut TcpStream,
    body: &[u8],
    runner: &AnyRunner,
    vocab: &Vocab,
    st: &SpecialTokens,
    ctx: u32,
    sse_open: bool,
) -> std::io::Result<()> {
    let req: Value = match serde_json::from_slice(body) {
        Ok(v) => v,
        Err(e) => return http::write_json(stream, 400, &err_body(&format!("invalid JSON: {e}"))),
    };
    let (genreq, stream_mode) = match anthropic::parse_messages_request(&req, ctx) {
        Ok(v) => v,
        Err(e) => return http::write_json(stream, 400, &err_body(&e)),
    };
    if stream_mode {
        if !sse_open {
            http::write_sse_headers(stream)?;
        }
        // Keep the socket warm while prefill runs — it streams nothing until the first
        // token, and a long prefill (a 3k-token agent prompt on a 32B is seconds to
        // minutes) otherwise exceeds the client's idle timeout and the request is aborted
        // before any output. Claude Code reports this as
        // "API Error: Stream idle timeout - no chunks received".
        // `stop()` joins the pinger before we write anything else, so the two never
        // interleave. This mirrors the long-standing /v1/chat/completions behaviour; the
        // Anthropic path (which Claude Code uses) never had it.
        let mut keepalive = match sse_keepalive_interval() {
            Some(iv) => Some(http::KeepAlive::start(stream.try_clone()?, iv)),
            None => None,
        };
        let mut sink = anthropic::AnthSink::new(model_id());
        let mut emit = |ev: GenEvent| -> std::io::Result<()> {
            if let Some(k) = keepalive.as_mut() {
                k.stop();
            }
            sink.on(stream, ev)
        };
        generate(runner, vocab, st, &genreq, &mut emit)
    } else {
        let c = collect(runner, vocab, st, &genreq)?;
        if let Some(e) = c.error {
            return http::write_json(stream, 500, &err_body(&e));
        }
        http::write_json(
            stream,
            200,
            &anthropic::final_message_json(
                &anthropic::gen_id(),
                model_id(),
                &c.content,
                &c.reasoning,
                &c.tool_calls,
                &c.finish,
                c.prompt_tokens,
                c.completion_tokens,
            ),
        )
    }
}

fn handle_responses(
    stream: &mut TcpStream,
    body: &[u8],
    runner: &AnyRunner,
    vocab: &Vocab,
    st: &SpecialTokens,
    ctx: u32,
    sse_open: bool,
) -> std::io::Result<()> {
    let req: Value = match serde_json::from_slice(body) {
        Ok(v) => v,
        Err(e) => return http::write_json(stream, 400, &err_body(&format!("invalid JSON: {e}"))),
    };
    let (genreq, stream_mode) = match responses::parse_responses_request(&req, ctx) {
        Ok(v) => v,
        Err(e) => return http::write_json(stream, 400, &err_body(&e)),
    };
    if stream_mode {
        if !sse_open {
            http::write_sse_headers(stream)?;
        }
        // Keep the socket warm while prefill runs — it streams nothing until the first
        // token, and a long prefill (a 3k-token agent prompt on a 32B is seconds to
        // minutes) otherwise exceeds the client's idle timeout and the request is aborted
        // before any output. Claude Code reports this as
        // "API Error: Stream idle timeout - no chunks received".
        // `stop()` joins the pinger before we write anything else, so the two never
        // interleave. This mirrors the long-standing /v1/chat/completions behaviour; the
        // Anthropic path (which Claude Code uses) never had it.
        let mut keepalive = match sse_keepalive_interval() {
            Some(iv) => Some(http::KeepAlive::start(stream.try_clone()?, iv)),
            None => None,
        };
        let mut sink = responses::RespSink::new(model_id());
        let mut emit = |ev: GenEvent| -> std::io::Result<()> {
            if let Some(k) = keepalive.as_mut() {
                k.stop();
            }
            sink.on(stream, ev)
        };
        generate(runner, vocab, st, &genreq, &mut emit)
    } else {
        let c = collect(runner, vocab, st, &genreq)?;
        if let Some(e) = c.error {
            return http::write_json(stream, 500, &err_body(&e));
        }
        http::write_json(
            stream,
            200,
            &responses::final_response_json(
                &responses::gen_id(),
                model_id(),
                &c.content,
                &c.reasoning,
                &c.tool_calls,
                c.prompt_tokens,
                c.completion_tokens,
            ),
        )
    }
}

fn handle_completions(
    stream: &mut TcpStream,
    body: &[u8],
    runner: &AnyRunner,
    vocab: &Vocab,
    st: &SpecialTokens,
    ctx: u32,
    sse_open: bool,
) -> std::io::Result<()> {
    let req: Value = match serde_json::from_slice(body) {
        Ok(v) => v,
        Err(e) => return http::write_json(stream, 400, &err_body(&format!("invalid JSON: {e}"))),
    };
    let (genreq, stream_mode) = match openai::parse_completion_request(&req, ctx) {
        Ok(v) => v,
        Err(e) => return http::write_json(stream, 400, &err_body(&e)),
    };
    let id = openai::gen_id();
    let created = openai::now_secs();
    if stream_mode {
        if !sse_open {
            http::write_sse_headers(stream)?;
        }
        // Keep the socket warm while prefill runs — it streams nothing until the first
        // token, and a long prefill (a 3k-token agent prompt on a 32B is seconds to
        // minutes) otherwise exceeds the client's idle timeout and the request is aborted
        // before any output. Claude Code reports this as
        // "API Error: Stream idle timeout - no chunks received".
        // `stop()` joins the pinger before we write anything else, so the two never
        // interleave. This mirrors the long-standing /v1/chat/completions behaviour; the
        // Anthropic path (which Claude Code uses) never had it.
        let mut keepalive = match sse_keepalive_interval() {
            Some(iv) => Some(http::KeepAlive::start(stream.try_clone()?, iv)),
            None => None,
        };
        let mut emit = |ev: GenEvent| -> std::io::Result<()> {
            if let Some(k) = keepalive.as_mut() {
                k.stop();
            }
            match ev {
                GenEvent::Content(t) => http::write_sse_data(
                    stream,
                    &openai::text_completion_chunk(&id, created, model_id(), &t, None),
                ),
                GenEvent::Done { finish_reason, .. } => {
                    http::write_sse_data(
                        stream,
                        &openai::text_completion_chunk(
                            &id,
                            created,
                            model_id(),
                            "",
                            Some(&finish_reason),
                        ),
                    )?;
                    http::write_sse_data(stream, "[DONE]")
                }
                // The error frame is not a terminator: an OpenAI-style client
                // reads until `data: [DONE]`, so without it the turn ends as a
                // dropped connection and the message we just sent is discarded.
                GenEvent::Error(e) => {
                    http::write_sse_data(stream, &err_body(&e))?;
                    http::write_sse_data(stream, "[DONE]")
                }
                _ => Ok(()),
            }
        };
        generate(runner, vocab, st, &genreq, &mut emit)
    } else {
        let c = collect(runner, vocab, st, &genreq)?;
        if let Some(e) = c.error {
            return http::write_json(stream, 500, &err_body(&e));
        }
        http::write_json(
            stream,
            200,
            &openai::final_text_completion(
                &id,
                created,
                model_id(),
                &c.content,
                &c.finish,
                c.prompt_tokens,
                c.completion_tokens,
            ),
        )
    }
}

/// Count the tokens the engine would actually PREFILL for `messages` — i.e. the
/// CHAT-TEMPLATED prompt, not the raw text.
///
/// Exists because the app cannot get this from the wire for every engine: our server
/// emits an early `usage` chunk carrying `prompt_tokens`, but antirez's C engine
/// (`--engine reference`, which serves GLM) emits **no usage block at all** — measured:
/// 2 usage chunks from ours, 0 from his. The client then had `prompt_tokens == 0` and
/// showed `prefill = 0 / TTFT = 0.00 tok/s`, which reads as "infinitely slow" when the
/// truth is "unknown".
///
/// Must reuse the SERVER's own tokenizer + template + arch dispatch, or it would answer
/// a different question than the one the number implies. The app's old inline hint was
/// `prompt.count / 4` — that gives ~7 for a prompt the engine actually prefills as 13,
/// so counting the raw text would just swap one wrong number for another.
///
/// Weights are never touched: `GgufFile::open` + `Vocab::from_gguf` read metadata only,
/// so this stays cheap enough to call per keystroke.
///
/// `think` is threaded rather than defaulted: it changes the template (and so the count),
/// and a prefill rate computed from a different prompt than the engine ran is just a
/// prettier version of the 0.00 bug.
pub fn count_prompt_tokens(
    model_path: &str,
    messages: &[(String, String)],
    think: ds4_engine::tokenizer::ThinkMode,
) -> anyhow::Result<usize> {
    use ds4_engine::gguf::GgufFile;
    use ds4_engine::tokenizer::ChatMessage;

    let path = Path::new(model_path);
    let gguf = GgufFile::open(path).map_err(|e| anyhow::anyhow!("gguf: {e}"))?;
    let vocab = Vocab::from_gguf(&gguf).map_err(|e| anyhow::anyhow!("tokenizer: {e}"))?;
    let msgs: Vec<ChatMessage<'_>> = messages
        .iter()
        .map(|(role, content)| ChatMessage { role, content })
        .collect();

    // Same arch dispatch as `run_with_shutdown` picks the runner (and therefore the
    // template) with. Keep these in step: a template mismatch silently miscounts.
    #[cfg(feature = "metal")]
    let arch = backend::gguf_arch_pub(path).unwrap_or_default();
    #[cfg(not(feature = "metal"))]
    let arch = String::new();

    let n = if arch.starts_with("glm") {
        let st = vocab
            .special_tokens_glm()
            .map_err(|e| anyhow::anyhow!("glm special tokens: {e}"))?;
        vocab.build_chat_prompt_glm(&st, &msgs).len()
    } else if arch == "laguna" {
        let st = vocab
            .special_tokens_laguna()
            .map_err(|e| anyhow::anyhow!("laguna special tokens: {e}"))?;
        vocab.build_chat_prompt_laguna(&st, &msgs, think).len()
    } else if arch.starts_with("qwen") {
        // qwen2/qwen3/qwen35moe (Qwen3.6): the builder auto-detects R1 vs ChatML.
        let st = vocab
            .special_tokens_qwen()
            .map_err(|e| anyhow::anyhow!("qwen special tokens: {e}"))?;
        vocab.build_chat_prompt_qwen(&st, &msgs, think, None).len()
    } else {
        let st = vocab
            .special_tokens()
            .map_err(|e| anyhow::anyhow!("special tokens: {e}"))?;
        vocab.build_chat_prompt(&st, &msgs, think, None).len()
    };
    Ok(n)
}

#[cfg(test)]
mod prompt_count_tests {
    /// The count MUST equal what the engine actually prefills. The wire says 13 for this
    /// exact prompt on the GLM model (captured from our own SSE `usage.prompt_tokens`),
    /// while the app's old `prompt.count / 4` hint says ~7. If this drifts, the prefill
    /// rate silently reports a number computed from a prompt that was never run.
    #[test]
    #[ignore] // needs the 211 GB GLM gguf; run with --ignored on a box that has it
    fn glm_count_matches_the_wire() {
        let m = concat!(
            env!("HOME"),
            "/models/glm5.2-iq2xxs/GLM-5.2-UD-IQ2_XXS_RoutedIQ2XXS_blk78Q2K.gguf"
        );
        let n = super::count_prompt_tokens(
            m,
            &[(
                "user".to_string(),
                "Where is the capital of China?".to_string(),
            )],
            ds4_engine::tokenizer::ThinkMode::None,
        )
        .expect("count");
        assert_eq!(
            n, 13,
            "prompt_tokens must match the engine's own count from the SSE usage chunk"
        );
    }

    /// Laguna (`laguna` arch) has its own template: `〈|EOS|〉` prefix, `<system>`/`<user>`
    /// as plain BPE text, `<assistant>` + `</think>` to open the turn. Before this was
    /// wired the count fell through to the DeepSeek builder and errored (missing
    /// `<｜User｜>`) → -1 → prefill "n/a". This pins the real count so a template drift
    /// (e.g. dropping the Poolside default system) is caught.
    #[test]
    #[ignore] // needs the ~45 GB laguna gguf; run with --ignored on a box that has it
    fn laguna_count_is_real() {
        let m = concat!(
            env!("HOME"),
            "/models/laguna-s-2.1-RoutedQ2_K-Last27Q3_K.gguf"
        );
        let n = super::count_prompt_tokens(
            m,
            &[(
                "user".to_string(),
                "Where is the capital of China?".to_string(),
            )],
            ds4_engine::tokenizer::ThinkMode::None,
        )
        .expect("count");
        assert_eq!(
            n, 49,
            "laguna count must match the engine's rendered+tokenized prompt"
        );
    }

    /// Qwen3.6 (`qwen35moe` arch) is ChatML, same as qwen2/qwen3. Before this it fell
    /// through to the DeepSeek builder and errored → -1 → prefill "n/a".
    #[test]
    #[ignore] // needs the ~22 GB Qwen3.6 gguf; run with --ignored on a box that has it
    fn qwen35moe_count_is_real() {
        let m = concat!(env!("HOME"), "/models/Qwen_Qwen3.6-35B-A3B-Q4_K_M.gguf");
        let n = super::count_prompt_tokens(
            m,
            &[(
                "user".to_string(),
                "Where is the capital of China?".to_string(),
            )],
            ds4_engine::tokenizer::ThinkMode::None,
        )
        .expect("count");
        assert_eq!(
            n, 36,
            "qwen35moe count must match the ChatML-rendered prompt"
        );
    }
}

#[cfg(test)]
mod busy_tests {
    use super::*;

    /// REGRESSION GUARD for the worker wedge. The queue slot used to be released by a manual
    /// `fetch_sub` placed only AFTER `serve_inference` returned, so every other exit path —
    /// the 429 early return, a channel-send failure, a panic — leaked a slot. Leaked slots
    /// are permanent: `ahead` never falls back to 0, so the server 429s every subsequent
    /// request forever while sitting completely idle. `QueueSlot` releases on Drop, which
    /// covers all of those paths by construction.
    #[test]
    fn queue_slot_releases_on_every_exit_path() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;
        let q = Arc::new(AtomicUsize::new(0));

        // Normal scope exit.
        q.fetch_add(1, Ordering::SeqCst);
        {
            let _s = QueueSlot(q.clone());
        }
        assert_eq!(q.load(Ordering::SeqCst), 0, "slot leaked on normal exit");

        // Early return (the 429 path).
        fn early(q: Arc<AtomicUsize>) {
            q.fetch_add(1, Ordering::SeqCst);
            let _s = QueueSlot(q);
        }
        early(q.clone());
        assert_eq!(q.load(Ordering::SeqCst), 0, "slot leaked on early return");

        // Panic unwind.
        let qp = q.clone();
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            qp.fetch_add(1, Ordering::SeqCst);
            let _s = QueueSlot(qp.clone());
            panic!("boom");
        }));
        assert_eq!(q.load(Ordering::SeqCst), 0, "slot leaked on panic unwind");
    }

    /// Models the worker loop's panic isolation. This is a PATTERN test, not a test of the
    /// real loop (which is inline in `run` and needs a GPU runner): it asserts that
    /// catch_unwind + QueueSlot together give the two properties the loop depends on — a
    /// panicking request neither kills the worker nor leaks its queue slot. Before the
    /// isolation, an unwind escaped the single GPU worker and killed it permanently, leaving
    /// the server idle-but-429ing forever.
    #[test]
    fn panicking_job_neither_kills_the_worker_nor_leaks_its_slot() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;
        let q = Arc::new(AtomicUsize::new(0));
        let mut served = 0;

        for i in 0..5 {
            q.fetch_add(1, Ordering::SeqCst);
            let slot = QueueSlot(q.clone());
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                if i == 2 {
                    panic!("bad request");
                }
                i
            }));
            drop(slot);
            if r.is_ok() {
                served += 1;
            }
            // The loop must still be running after the panicking iteration.
            assert_eq!(q.load(Ordering::SeqCst), 0, "slot leaked at iteration {i}");
        }
        assert_eq!(
            served, 4,
            "worker stopped serving after a panicking request"
        );
    }

    #[test]
    fn busy_body_is_anthropic_shaped_and_retryable() {
        // Clients switch on `error.type` to decide a failure is retryable — a bare message
        // would be treated as a permanent error and not retried.
        let v: Value = serde_json::from_str(&busy_body(5)).unwrap();
        assert_eq!(v["type"], "error");
        assert_eq!(v["error"]["type"], "rate_limit_error");
        assert!(v["error"]["message"]
            .as_str()
            .unwrap()
            .contains("retry in 5s"));
    }

    #[test]
    fn retry_after_scales_with_depth_and_stays_bounded() {
        assert_eq!(retry_after_secs(1), 5);
        assert_eq!(retry_after_secs(3), 15);
        assert_eq!(retry_after_secs(0), 1, "never advertise a 0s retry");
        assert_eq!(
            retry_after_secs(1000),
            60,
            "capped so a client is not parked for hours"
        );
    }

    #[test]
    fn only_streaming_requests_can_be_pre_announced() {
        // wants_sse gates the pre-open path: a non-streaming body must NOT be pre-announced
        // (its reply is one JSON object, so an early 200 would foreclose a later error).
        let mk = |path: &str, body: &str| http::Request {
            method: "POST".into(),
            path: path.into(),
            body: body.as_bytes().to_vec(),
        };
        assert!(wants_sse(&mk("/v1/messages", r#"{"stream":true}"#)));
        assert!(!wants_sse(&mk("/v1/messages", r#"{"stream":false}"#)));
        assert!(
            !wants_sse(&mk("/v1/messages", r#"{}"#)),
            "absent stream flag = non-streaming"
        );
        assert!(
            !wants_sse(&mk("/health", r#"{"stream":true}"#)),
            "non-inference path"
        );
    }
}

/// Regression: the DS4_MIN_P escape hatch, which nothing else covers.
///
/// Pinned by 6c6c67b75 (antirez's Laguna hint: min-p 0.05 as the default). `openai::
/// min_p_tests` already checks that every ROUTE defaults on and that an explicit client
/// value wins. What no test touched is this function's own parsing: the 0.05 fallback
/// and, more easily broken, the range filter — an out-of-range or unparseable
/// DS4_MIN_P must fall back to the default rather than silently disable the floor.
#[cfg(test)]
mod min_p_env_override_regression {
    use super::default_min_p;

    /// DS4_MIN_P is process-global, so these run under one lock and always restore it.
    fn with_env(value: Option<&str>, f: impl FnOnce()) {
        use std::sync::Mutex;
        static LOCK: Mutex<()> = Mutex::new(());
        let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev = std::env::var("DS4_MIN_P").ok();
        match value {
            Some(v) => unsafe { std::env::set_var("DS4_MIN_P", v) },
            None => unsafe { std::env::remove_var("DS4_MIN_P") },
        }
        f();
        match prev {
            Some(v) => unsafe { std::env::set_var("DS4_MIN_P", v) },
            None => unsafe { std::env::remove_var("DS4_MIN_P") },
        }
    }

    #[test]
    fn defaults_to_five_percent() {
        with_env(None, || assert_eq!(default_min_p(), 0.05));
    }

    #[test]
    fn an_in_range_override_wins() {
        with_env(Some("0.1"), || assert_eq!(default_min_p(), 0.1));
        with_env(Some(" 0.2 "), || assert_eq!(default_min_p(), 0.2)); // trimmed
        with_env(Some("0"), || assert_eq!(default_min_p(), 0.0)); // 0 disables, deliberately
    }

    #[test]
    fn a_nonsense_override_falls_back_to_the_default() {
        // Not a silent 0.0: an unusable value must leave the floor in place.
        for bad in ["", "abc", "-0.5", "1.0", "2", "NaN"] {
            with_env(Some(bad), || {
                assert_eq!(default_min_p(), 0.05, "DS4_MIN_P={bad:?} must fall back");
            });
        }
    }
}
