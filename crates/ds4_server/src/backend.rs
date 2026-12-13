//! Backend cfg-alias seam.
//!
//! `ds4_server` is backend-agnostic: it drives a decode engine through a tiny,
//! stable surface (`DecodeRunner` + `DecodeSession` + the CPU `sampling`
//! module). The concrete backend crate is selected at compile time by a Cargo
//! feature and re-exported here so the rest of the server only ever names
//! `crate::backend::*`:
//!
//! * `--features metal` (default) → [`ds4_metal`] — macOS / Apple Metal.
//! * `--features cuda`            → `ds4_cuda` — aarch64-linux / NVIDIA DGX Spark.
//!
//! To add the CUDA backend: (1) create `crates/ds4_cuda` exposing
//! `decode_runner::{DecodeRunner, DecodeSession}` and `sampling` with the same
//! public signatures as `ds4_metal`; (2) uncomment the `ds4_cuda` dep + `cuda`
//! feature in `Cargo.toml`; (3) uncomment the `cuda` arm below. No other server
//! file changes. See the design notes for the exact surface a
//! backend must implement.

#[cfg(feature = "metal")]
pub use ds4_metal::{decode_runner, sampling};

#[cfg(feature = "metal")]
pub use ds4_metal::glm5_session::{GlmDecodeRunner, GlmDecodeSession};
#[cfg(feature = "metal")]
pub use ds4_metal::laguna_session::{LagunaDecodeRunner, LagunaDecodeSession};

#[cfg(feature = "metal")]
pub use ds4_metal::qwen_session::{QwenDecodeRunner, QwenDecodeSession};

#[cfg(feature = "metal")]
pub use ds4_metal::inkling2_session::{Inkling2DecodeRunner, Inkling2DecodeSession};

#[cfg(feature = "metal")]
pub use ds4_metal::v41_runner::{V41DecodeRunner, V41DecodeSession};

#[cfg(feature = "metal")]
pub use ds4_metal::bf16::{Bf16DecodeRunner, Bf16DecodeSession};

#[cfg(feature = "cuda")]
pub use ds4_cuda::{decode_runner, sampling};

use std::path::Path;

/// Architecture-dispatched decode runner: the DeepSeek-V4 engine by default, or
/// the GLM-5.2 engine (`glm-dsa` GGUFs) on Metal. Selected at load time by the
/// GGUF `general.architecture`. Owned by the server, shared across requests.
pub enum AnyRunner {
    Ds(decode_runner::DecodeRunner),
    #[cfg(feature = "metal")]
    Glm(GlmDecodeRunner),
    /// Laguna S 2.1 (Poolside `laguna` arch) — GQA + routed Q2_K/Q3_K MoE + Q8_0.
    #[cfg(feature = "metal")]
    Laguna(LagunaDecodeRunner),
    /// Qwen2 **dense** engine (`qwen2` GGUFs, e.g. DeepSeek-R1-Distill-Qwen-1.5B).
    #[cfg(feature = "metal")]
    Qwen(QwenDecodeRunner),
    /// Inkling-2-Small (`inkling2`): the one-token-at-a-time Metal session with
    /// the per-layer K/V cache, the four convolution histories and the block
    /// snapshots (`ds4_metal::inkling2_session`). Served since round 19.
    #[cfg(feature = "metal")]
    Inkling(Inkling2DecodeRunner),
    /// Hand-written **bf16 safetensors** engine (single-cb, GPU-resident) for
    /// dense Qwen2 models — the fast path when the model ships as a safetensors
    /// directory instead of a GGUF.
    #[cfg(feature = "metal")]
    Bf16(Bf16DecodeRunner),
    /// DeepSeek-V4.1-Flash (`deepseek41`) — hyper-connections, compressed-KV
    /// attention with an indexer, a routed MoE, and two engram tables read by
    /// hashed row rather than streamed.
    ///
    /// Ours alone: the pinned llama.cpp has no `deepseek41` arch at all.
    #[cfg(feature = "metal")]
    Ds41(V41DecodeRunner),
    /// In-process llama.cpp (`--engine llamacpp`), statically linked. Chosen by ENGINE
    /// selection (not GGUF arch): the model runs on llama.cpp's own kernels. Serves models
    /// our optimized engine doesn't (e.g. Qwen3.6-35B-A3B) at full clock inside the
    /// sandboxed MAS LaunchAgent, with no subprocess. See [`crate::llamacpp`].
    #[cfg(feature = "llamacpp")]
    Llama(crate::llamacpp::LlamaRunner),
}

/// If `path` names a safetensors model, return its directory: either a `.safetensors`
/// file (→ its parent) or a directory holding `config.json` + at least one
/// `*.safetensors`. Returns `None` for GGUFs / anything else.
#[cfg(feature = "metal")]
pub fn safetensors_dir(path: &Path) -> Option<std::path::PathBuf> {
    if path
        .extension()
        .map(|e| e == "safetensors")
        .unwrap_or(false)
    {
        return path.parent().map(|p| p.to_path_buf());
    }
    if path.is_dir() && path.join("config.json").is_file() {
        let has_st = std::fs::read_dir(path)
            .ok()?
            .filter_map(|e| e.ok())
            .any(|e| {
                e.path()
                    .extension()
                    .map(|x| x == "safetensors")
                    .unwrap_or(false)
            });
        if has_st {
            return Some(path.to_path_buf());
        }
    }
    None
}

impl AnyRunner {
    /// Open a model, choosing the engine by GGUF architecture. `raw_cap` is the
    /// DeepSeek SWA window; `ctx` sizes the GLM KV rings / Qwen KV cache.
    pub fn open(path: &Path, raw_cap: u32, ctx: u32) -> anyhow::Result<Self> {
        #[cfg(feature = "metal")]
        {
            // Safetensors model (dir with config.json, or a .safetensors file) →
            // the bf16 engine, before any GGUF probing.
            if let Some(dir) = safetensors_dir(path) {
                return Ok(AnyRunner::Bf16(Bf16DecodeRunner::open(&dir, ctx)?));
            }
            match gguf_arch_for_model(path).as_deref() {
                Some("laguna") => {
                    return Ok(AnyRunner::Laguna(LagunaDecodeRunner::open(path, ctx)?));
                }
                Some(a) if a.starts_with("glm") => {
                    return Ok(AnyRunner::Glm(GlmDecodeRunner::open(path, ctx)?));
                }
                Some("qwen2") | Some("qwen3") => {
                    return Ok(AnyRunner::Qwen(QwenDecodeRunner::open(path, ctx)?));
                }
                // V4.1 keeps its own raw KV window (128 rows) and grows the
                // compressed/indexer caches with the conversation, so `ctx` is
                // deliberately not passed on.
                Some("deepseek41") => {
                    return Ok(AnyRunner::Ds41(V41DecodeRunner::open(path)?));
                }
                // Inkling-2 (`inkling2`, Thinking Machines). Milestones M1/M2 of
                // the inkling2-stream campaign: resolve the split set, parse the
                // `inkling2.*` shape, build the vocabulary, and check every
                // tensor before refusing. M2 added a CPU reference forward
                // (`inkling2_forward`, exercised by `inkling2_probe --forward`),
                // not a served decode graph, so the served path still emits no
                // token. Without this arm the set fell through to the DeepSeek
                // layout validator, which mmaps the model DIRECTORY and reports
                // EINVAL -- a refusal that named the wrong cause.
                Some("inkling2") => {
                    let r = ds4_metal::inkling2_session::Inkling2DecodeRunner::open(path)?;
                    eprintln!(
                        "ds4-server: inkling2 served session — {} layers, window {}, decode capacity {}, vocab {}",
                        r.n_layer(),
                        r.window,
                        r.max_pos,
                        r.vocab_size
                    );
                    return Ok(AnyRunner::Inkling(r));
                }
                _ => {}
            }
        }
        let _ = ctx;
        Ok(AnyRunner::Ds(decode_runner::DecodeRunner::open(
            path, raw_cap,
        )?))
    }

    /// Open a model on the in-process llama.cpp engine, regardless of its GGUF arch. Used
    /// when the user selected `--engine llamacpp` (an engine choice, not an arch dispatch).
    /// `spec_type` (e.g. `"draft-mtp"`) arms speculative decode; `draft_model` is a separate
    /// draft GGUF for the general case (`None` with `draft-mtp` → the embedded MTP head).
    #[cfg(feature = "llamacpp")]
    pub fn open_llama(
        path: &Path,
        ctx: u32,
        spec_type: Option<String>,
        draft_model: Option<String>,
    ) -> anyhow::Result<Self> {
        crate::llamacpp::LlamaRunner::open_with_spec(path, ctx, spec_type, draft_model)
            .map(AnyRunner::Llama)
            .map_err(anyhow::Error::msg)
    }
}

/// Peek the GGUF `general.architecture` metadata (lower-cased), used to pick the
/// engine: `glm*` → GLM-5.2 MLA/DSA/MoE engine; `qwen2` → the dense Qwen2 engine;
/// anything else → the DeepSeek-V4 engine.
#[cfg(feature = "metal")]
pub fn gguf_arch_pub(path: &Path) -> Option<String> {
    gguf_arch(path)
}

/// Architecture of a model path, including a shard directory. V4.1 is
/// distributed as a directory of `…-of-00005.gguf` shards; probing the
/// directory itself would fail and send the split model to the V4-Flash
/// loader, which then fails on the directory.
#[cfg(feature = "metal")]
fn gguf_arch_for_model(path: &Path) -> Option<String> {
    if !path.is_dir() {
        return gguf_arch(path);
    }
    let mut shards: Vec<std::path::PathBuf> = std::fs::read_dir(path)
        .ok()?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "gguf"))
        .collect();
    shards.sort();
    shards.first().and_then(|p| gguf_arch(p))
}

#[cfg(feature = "metal")]
fn gguf_arch(path: &Path) -> Option<String> {
    use ds4_engine::gguf::{GgufFile, MetaValue};
    match GgufFile::open(path) {
        Ok(g) => match g.get_meta("general.architecture") {
            Some(MetaValue::String(s)) => Some(s.to_ascii_lowercase()),
            _ => None,
        },
        Err(_) => None,
    }
}

/// Build a [`Vocab`](ds4_engine::tokenizer::Vocab) from an HF `tokenizer.json`
/// (BPE model) in `dir` — the safetensors-side counterpart of
/// [`Vocab::from_gguf`](ds4_engine::tokenizer::Vocab::from_gguf). It sources the
/// SAME byte-encoded tokens + space-separated merges the GGUF carries (both are
/// derived from this file upstream), so the server's prompt-build / encode /
/// decode pipeline is byte-identical whether the model ships as `.gguf` or as a
/// safetensors directory. `added_tokens` (the `<｜User｜>` / `<｜Assistant｜>` /
/// eos markers, ids past `model.vocab`) are placed at their ids.
#[cfg(feature = "metal")]
pub fn vocab_from_tokenizer_json(dir: &Path) -> anyhow::Result<ds4_engine::tokenizer::Vocab> {
    use anyhow::Context;
    let p = dir.join("tokenizer.json");
    let raw = std::fs::read(&p).with_context(|| format!("read {}", p.display()))?;
    let v: serde_json::Value = serde_json::from_slice(&raw).context("parse tokenizer.json")?;
    let model = v.get("model").context("tokenizer.json: missing .model")?;
    let vocab = model
        .get("vocab")
        .and_then(|x| x.as_object())
        .context("tokenizer.json: missing .model.vocab")?;
    let added = v
        .get("added_tokens")
        .and_then(|x| x.as_array())
        .cloned()
        .unwrap_or_default();

    // id_to_token sized to the max id across model.vocab and added_tokens.
    let mut max_id = 0u64;
    for id in vocab.values() {
        if let Some(n) = id.as_u64() {
            max_id = max_id.max(n);
        }
    }
    for t in &added {
        if let Some(n) = t.get("id").and_then(|x| x.as_u64()) {
            max_id = max_id.max(n);
        }
    }
    // The model's lm-head is `config.json:vocab_size` wide (e.g. 151936), which
    // is larger than the tokenizer's defined ids (0..=151664 here) — the gguf
    // pads the gap with reserved slots. Size `id_to_token` to the full vocab so a
    // sampled reserved id can never index out of bounds; fill the gap with unique
    // placeholders (never produced by `encode`, so tokenization is unaffected).
    let cfg_vocab = std::fs::read(dir.join("config.json"))
        .ok()
        .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
        .and_then(|c| c.get("vocab_size").and_then(|x| x.as_u64()))
        .unwrap_or(0);
    let n = (max_id + 1).max(cfg_vocab) as usize;
    let mut tokens: Vec<String> = (0..n).map(|i| format!("<|reserved_{i}|>")).collect();
    for (tok, id) in vocab {
        if let Some(k) = id.as_u64() {
            tokens[k as usize] = tok.clone();
        }
    }
    // added_tokens override / fill the special-marker ids past the BPE vocab.
    for t in &added {
        if let (Some(k), Some(c)) = (
            t.get("id").and_then(|x| x.as_u64()),
            t.get("content").and_then(|x| x.as_str()),
        ) {
            tokens[k as usize] = c.to_string();
        }
    }

    // merges: array of "a b" strings (older) or ["a","b"] pairs (newer tokenizers).
    let merges = model
        .get("merges")
        .and_then(|x| x.as_array())
        .context("tokenizer.json: missing .model.merges")?
        .iter()
        .map(|m| match m {
            serde_json::Value::String(s) => s.clone(),
            serde_json::Value::Array(a) => a
                .iter()
                .filter_map(|e| e.as_str())
                .collect::<Vec<_>>()
                .join(" "),
            _ => String::new(),
        })
        .collect::<Vec<String>>();

    Ok(ds4_engine::tokenizer::Vocab::new(tokens, merges))
}

/// Cross-check that a safetensors `tokenizer.json`-derived `Vocab` encodes
/// byte-identically to the same model's GGUF-derived `Vocab`. Gated on env vars
/// (needs both artifacts of the SAME model on disk):
/// `DS4_TEST_GGUF=<qwen2 .gguf>` `DS4_TEST_STDIR=<safetensors dir>`.
#[cfg(all(test, feature = "metal"))]
mod tok_json_tests {
    use super::vocab_from_tokenizer_json;
    use ds4_engine::gguf::GgufFile;
    use ds4_engine::tokenizer::Vocab;
    use std::path::Path;

    #[test]
    fn tokenizer_json_matches_gguf() {
        let (Ok(gguf), Ok(stdir)) = (
            std::env::var("DS4_TEST_GGUF"),
            std::env::var("DS4_TEST_STDIR"),
        ) else {
            eprintln!("skip: set DS4_TEST_GGUF + DS4_TEST_STDIR");
            return;
        };
        let g = GgufFile::open(Path::new(&gguf)).expect("open gguf");
        let vg = Vocab::from_gguf(&g).expect("gguf vocab");
        let vj = vocab_from_tokenizer_json(Path::new(&stdir)).expect("json vocab");
        assert_eq!(vg.n_vocab(), vj.n_vocab(), "vocab size mismatch");
        for s in [
            "Hello, world!",
            "The capital of France is Paris.",
            "Count from one to twenty.",
            "def f(x):\n    return x * x",
            "中文测试 mixed 123",
        ] {
            assert_eq!(vg.encode(s), vj.encode(s), "encode mismatch for {s:?}");
        }
        eprintln!("[tok] gguf≡json for {} tokens", vg.n_vocab());
    }
}

// Guard: exactly one backend feature must be active. Without this, a
// `--no-default-features` build would compile an empty `backend` module and
// fail with confusing "unresolved import" errors elsewhere.
#[cfg(not(any(feature = "metal", feature = "cuda")))]
compile_error!(
    "ds4_server requires exactly one backend feature: \
     `--features metal` (macOS) or `--features cuda` (aarch64-linux). \
     The default is `metal`."
);
