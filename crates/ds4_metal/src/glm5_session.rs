//! GLM-5.2 decode session adapter — exposes the SAME shape as
//! [`crate::decode_runner::DecodeRunner`] / `DecodeSession` (open → new → prefill
//! → step/logits/pos) but backed by the GLM-5.2 engine (`glm5_stream_metal`).
//!
//! This lets `ds4_server` drive GLM-5.2 through the same generation loop it uses
//! for DeepSeek-V4, selected by GGUF architecture at load time (see the server's
//! `AnyRunner`). The GLM engine has its own MLA + DeepSeek-Sparse-Attention +
//! GlmMoeDsa forward; here we only wrap its per-token `decode_step_metal`.

use std::path::Path;

use anyhow::Result;

use ds4_engine::glm5_ref::DefaultsGlm5;
use ds4_engine::glm5_stream::{n_transformer_layers, Glm5KvCache, ShardedGguf};

use crate::glm5_stream_metal::{decode_step_metal, prefill_batched_metal, Glm5KvCacheGpu};
use crate::MetalDispatcher;

/// Long-lived GLM-5.2 model handle: sharded weights + config + Metal dispatcher.
/// Mirrors `DecodeRunner` (owned by the server, shared across requests). `!Send`
/// (holds the Metal dispatcher) — created and used on the server's worker thread.
pub struct GlmDecodeRunner {
    cfg: DefaultsGlm5,
    g: ShardedGguf,
    d: MetalDispatcher,
    n_tr: usize,
    /// KV-ring capacity (max positions) — sized from the server `ctx`.
    cap: usize,
}

impl GlmDecodeRunner {
    /// Open a (sharded) GLM-5.2 GGUF. `ctx` is the max context length; it sizes
    /// the per-layer GPU KV rings (prompt + generated positions).
    pub fn open(path: &Path, ctx: u32) -> Result<Self> {
        let g = ShardedGguf::open(path)?;
        let mut cfg = DefaultsGlm5::from_gguf(g.meta_gguf())?;
        g.fixup_config(&mut cfg);
        let d = MetalDispatcher::new()?;
        let n_tr = n_transformer_layers(&cfg, &g);
        Ok(Self {
            cfg,
            g,
            d,
            n_tr,
            cap: ctx.max(1) as usize,
        })
    }

    /// Vocab size (for sanity/logging).
    pub fn vocab_size(&self) -> usize {
        self.cfg.vocab_size
    }
}

/// Per-request GLM decode state: CPU + GPU KV caches + last-token logits.
/// Mirrors `DecodeSession<'r>` (borrows the runner for the request's lifetime).
pub struct GlmDecodeSession<'r> {
    r: &'r GlmDecodeRunner,
    cache: Glm5KvCache,
    gpu: Glm5KvCacheGpu,
    logits: Vec<f32>,
}

impl<'r> GlmDecodeSession<'r> {
    pub fn new(r: &'r GlmDecodeRunner) -> Self {
        let cache = Glm5KvCache::new(r.n_tr);
        let gpu = Glm5KvCacheGpu::new(
            &r.d,
            r.n_tr,
            r.cap,
            r.cfg.kv_lora_rank,
            r.cfg.qk_rope_head_dim,
            r.cfg.index_head_dim,
            r.cfg.num_attention_heads,
            r.cfg.qk_nope_head_dim,
            r.cfg.v_head_dim,
        );
        Self {
            r,
            cache,
            gpu,
            logits: Vec::new(),
        }
    }

    /// Prefill the prompt; after it, `logits()` is the next-token distribution.
    ///
    /// Batched: the whole prompt goes through the layers in ONE pass. This used to
    /// loop `decode_step_metal` per prompt token — i.e. it paid a full decode step
    /// for every token of the prompt. Measured 2026-07-15 on the 211 GB IQ2_XXS
    /// model: TTFT **1463.9 s for a 255-token prompt** (5.7 s/token ≈ our decode
    /// rate), vs antirez's C at 91.5 s on the same box/file/request — a 16× gap that
    /// was entirely this loop. `prefill_batched_metal` already existed, gated by
    /// `prefill_full_parity_metal` and measured at 2.15×; the session simply never
    /// called it.
    ///
    /// Gates mirror `generate_greedy_kv_metal` EXACTLY (do not diverge — that pairing
    /// is what the parity gate covers): batched only when the prompt fits under
    /// `index_topk` (beyond it the indexer activates mid-prefill, which the batched
    /// path does not model) and `DS4_PREFILL_BATCHED != 0`. Otherwise per-token.
    pub fn prefill(&mut self, prompt_tokens: &[i32]) -> Result<()> {
        let batched_ok = prompt_tokens.len() <= self.r.cfg.index_topk
            && std::env::var("DS4_PREFILL_BATCHED")
                .map(|v| v != "0")
                .unwrap_or(true);
        if batched_ok && !prompt_tokens.is_empty() {
            let prompt: Vec<usize> = prompt_tokens.iter().map(|&t| t as usize).collect();
            self.logits = prefill_batched_metal(
                &prompt,
                &self.r.cfg,
                &self.r.g,
                &self.r.d,
                &mut self.cache,
                &mut self.gpu,
            )?;
            return Ok(());
        }
        for &t in prompt_tokens {
            self.logits = decode_step_metal(
                t as usize,
                &self.r.cfg,
                &self.r.g,
                &self.r.d,
                &mut self.cache,
                &mut self.gpu,
            )?;
        }
        Ok(())
    }

    /// Advance one token; updates `logits()`.
    pub fn step(&mut self, token: i32) -> Result<()> {
        self.logits = decode_step_metal(
            token as usize,
            &self.r.cfg,
            &self.r.g,
            &self.r.d,
            &mut self.cache,
            &mut self.gpu,
        )?;
        Ok(())
    }

    /// Last-token logits over the vocabulary.
    pub fn logits(&self) -> &[f32] {
        &self.logits
    }

    /// Current position (tokens consumed so far).
    pub fn pos(&self) -> u32 {
        self.cache.n_pos as u32
    }
}
