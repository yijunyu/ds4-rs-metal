//! Inkling-2 (`inkling2`) split GGUF: shape, vocabulary, and tensor contract.
//!
//! This is milestone **M1** of the `inkling2-stream` campaign: read the model,
//! prove the split set is complete, and refuse anything that would let a later
//! graph run on a guessed default. It does not decode.
//!
//! Why it exists: before this module, `ds4-server` had no `inkling2` arm, so the
//! file fell through to `decode_runner::DecodeRunner::open`, whose first act is
//! to `mmap` the model **directory** (the frozen benchmark passes shard sets as
//! directories) and fail with `EINVAL`. That refusal named the wrong cause. The
//! loader below resolves the shards by their own `split.no`/`split.count`
//! metadata, reads `inkling2.*` into a [`InklingShape`], builds the vocabulary
//! from shard 0's `tokenizer.ggml.*` arrays, and checks every tensor the model
//! declares against the shape it declares. The served arm still refuses after
//! that (no decode graph), but the refusal is now the loader's verdict.
//!
//! The subject model is the five-shard UD-IQ2_XXS set: 48 layers, 384 routed
//! experts (8 used per token), 48 heads / 8 KV heads at 128 dims, a 1,048,576
//! context, and a 1024-token sliding window on 40 of 48 layers (the global
//! layers are every sixth from layer 5).

use anyhow::{anyhow, bail, Context, Result};
use ds4_engine::gguf::{GgufFile, MetaValue};
use ds4_engine::glm5_stream::ShardedGguf;
use ds4_engine::tokenizer::Vocab;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

pub const ARCH: &str = "inkling2";

/// Second dim of `blk.N.attn_res_query.weight` on a **global** layer (3). It is
/// not declared by any `inkling2.*` key: the set itself is the only source, and
/// every global layer carries exactly this value. Sliding-window layers carry a
/// plain `[d_embd]` query instead. Named here so the tensor contract states the
/// observed fact rather than a guess dressed as a derived one; the graph
/// milestone must confirm what the three streams are before using them.
pub const ATTENTION_RES_GLOBAL_GROUPS: u64 = 3;

// --------------------------------------------------------------- metadata

fn opt_u32(g: &GgufFile, key: &str) -> Option<u32> {
    match g.get_meta(key) {
        Some(MetaValue::U8(v)) => Some(*v as u32),
        Some(MetaValue::I8(v)) if *v >= 0 => Some(*v as u32),
        Some(MetaValue::U16(v)) => Some(*v as u32),
        Some(MetaValue::I16(v)) if *v >= 0 => Some(*v as u32),
        Some(MetaValue::U32(v)) => Some(*v),
        Some(MetaValue::I32(v)) if *v >= 0 => Some(*v as u32),
        Some(MetaValue::U64(v)) if *v <= u32::MAX as u64 => Some(*v as u32),
        _ => None,
    }
}

fn opt_u64(g: &GgufFile, key: &str) -> Option<u64> {
    match g.get_meta(key) {
        Some(MetaValue::U8(v)) => Some(*v as u64),
        Some(MetaValue::I8(v)) if *v >= 0 => Some(*v as u64),
        Some(MetaValue::U16(v)) => Some(*v as u64),
        Some(MetaValue::I16(v)) if *v >= 0 => Some(*v as u64),
        Some(MetaValue::U32(v)) => Some(*v as u64),
        Some(MetaValue::I32(v)) if *v >= 0 => Some(*v as u64),
        Some(MetaValue::U64(v)) => Some(*v),
        _ => None,
    }
}

fn req_u32(g: &GgufFile, key: &str) -> Result<u32> {
    opt_u32(g, key).ok_or_else(|| anyhow!("missing or non-integer inkling2 metadata `{key}`"))
}

fn req_f32(g: &GgufFile, key: &str) -> Result<f32> {
    match g.get_meta(key) {
        Some(MetaValue::F32(v)) => Ok(*v),
        Some(MetaValue::F64(v)) => Ok(*v as f32),
        _ => bail!("missing or non-float inkling2 metadata `{key}`"),
    }
}

fn req_bool(g: &GgufFile, key: &str) -> Result<bool> {
    match g.get_meta(key) {
        Some(MetaValue::Bool(v)) => Ok(*v),
        _ => bail!("missing or non-boolean inkling2 metadata `{key}`"),
    }
}

fn req_bool_array(g: &GgufFile, key: &str) -> Result<Vec<bool>> {
    match g.get_meta(key) {
        Some(MetaValue::Array { values, .. }) => values
            .iter()
            .enumerate()
            .map(|(i, v)| match v {
                MetaValue::Bool(b) => Ok(*b),
                other => Err(anyhow!("{key}[{i}]: expected bool, got {other:?}")),
            })
            .collect(),
        _ => bail!("missing or non-array inkling2 metadata `{key}`"),
    }
}

// ------------------------------------------------------------------ shape

/// Everything `inkling2.*` declares that a decode graph would need. Values are
/// taken verbatim; the checks below are invariants between them, not defaults.
#[derive(Debug, Clone)]
pub struct InklingShape {
    pub n_layer: u32,
    pub context_length: u32,
    pub d_embd: u32,
    pub d_ff: u32,
    pub n_head: u32,
    pub n_head_kv: u32,
    pub key_len: u32,
    pub value_len: u32,
    pub rms_eps: f32,
    pub n_expert: u32,
    pub n_expert_used: u32,
    pub d_expert_ff: u32,
    pub expert_weights_scale: f32,
    /// SITU activation constants. The GGUF also writes them as
    /// `inkling2.mlp_gate_softcap` / `mlp_up_softcap`; the reference reads only
    /// these names, and the values agree (4.0 / 25.0 on the subject model).
    pub situ_beta: f32,
    pub situ_linear_beta: f32,
    pub final_logit_softcapping: f32,
    /// Sliding-window extent; every layer also carries a relative-attention
    /// table of the same extent (`rel_extent`), which the retired campaign
    /// measured to be shared by the two mechanisms.
    pub sliding_window: u32,
    /// One entry per layer: `true` = sliding-window layer, `false` = global.
    pub sliding_window_pattern: Vec<bool>,
    pub d_rel: u32,
    pub rel_extent: u32,
    pub rel_extent_swa: u32,
    pub shortconv_kernel: u32,
    /// LM-head width (padded: 201,024 for the subject model).
    pub vocab_size: u32,
    /// Tokenizer id count (200,058); the gap to `vocab_size` is reserved.
    pub unpadded_vocab_size: u32,
    pub log_scaling_n_floor: u32,
    pub log_scaling_alpha: f32,
    pub qk_clip_threshold: f32,
    pub rel_clip_threshold: f32,
    pub attn_res_block_size: u32,
    pub attn_res_normalize_values: bool,
    pub mlp_gate_softcap: f32,
    pub mlp_up_softcap: f32,
    pub value_norm: bool,
}

impl InklingShape {
    pub fn from_gguf(g: &GgufFile) -> Result<Self> {
        match g.get_meta("general.architecture") {
            Some(MetaValue::String(s)) if s.eq_ignore_ascii_case(ARCH) => {}
            Some(MetaValue::String(s)) => bail!("this is a `{s}` file, not `{ARCH}`"),
            _ => bail!("the file declares no general.architecture"),
        }
        let s = Self {
            n_layer: req_u32(g, "inkling2.block_count")?,
            context_length: req_u32(g, "inkling2.context_length")?,
            d_embd: req_u32(g, "inkling2.embedding_length")?,
            d_ff: req_u32(g, "inkling2.feed_forward_length")?,
            n_head: req_u32(g, "inkling2.attention.head_count")?,
            n_head_kv: req_u32(g, "inkling2.attention.head_count_kv")?,
            key_len: req_u32(g, "inkling2.attention.key_length")?,
            value_len: req_u32(g, "inkling2.attention.value_length")?,
            rms_eps: req_f32(g, "inkling2.attention.layer_norm_rms_epsilon")?,
            n_expert: req_u32(g, "inkling2.expert_count")?,
            n_expert_used: req_u32(g, "inkling2.expert_used_count")?,
            d_expert_ff: req_u32(g, "inkling2.expert_feed_forward_length")?,
            expert_weights_scale: req_f32(g, "inkling2.expert_weights_scale")?,
            situ_beta: req_f32(g, "inkling2.activation.situ_beta")?,
            situ_linear_beta: req_f32(g, "inkling2.activation.situ_linear_beta")?,
            final_logit_softcapping: req_f32(g, "inkling2.final_logit_softcapping")?,
            sliding_window: req_u32(g, "inkling2.attention.sliding_window")?,
            sliding_window_pattern: req_bool_array(
                g,
                "inkling2.attention.sliding_window_pattern",
            )?,
            d_rel: req_u32(g, "inkling2.d_rel")?,
            rel_extent: req_u32(g, "inkling2.rel_extent")?,
            rel_extent_swa: req_u32(g, "inkling2.rel_extent_swa")?,
            shortconv_kernel: req_u32(g, "inkling2.shortconv_kernel")?,
            vocab_size: req_u32(g, "inkling2.vocab_size")?,
            unpadded_vocab_size: req_u32(g, "inkling2.unpadded_vocab_size")?,
            log_scaling_n_floor: req_u32(g, "inkling2.log_scaling_n_floor")?,
            log_scaling_alpha: req_f32(g, "inkling2.log_scaling_alpha")?,
            qk_clip_threshold: req_f32(g, "inkling2.qk_clip_threshold")?,
            rel_clip_threshold: req_f32(g, "inkling2.rel_clip_threshold")?,
            attn_res_block_size: req_u32(g, "inkling2.attn_res.block_size")?,
            attn_res_normalize_values: req_bool(g, "inkling2.attn_res_normalize_values")?,
            mlp_gate_softcap: req_f32(g, "inkling2.mlp_gate_softcap")?,
            mlp_up_softcap: req_f32(g, "inkling2.mlp_up_softcap")?,
            value_norm: req_bool(g, "inkling2.value_norm")?,
        };
        s.validate()?;
        Ok(s)
    }

    fn validate(&self) -> Result<()> {
        if self.n_layer == 0 || self.n_layer > 512 {
            bail!("inkling2: implausible block_count {}", self.n_layer);
        }
        if self.n_head == 0 || self.n_head_kv == 0 || self.n_head % self.n_head_kv != 0 {
            bail!(
                "inkling2: head_count {} is not a multiple of head_count_kv {}",
                self.n_head,
                self.n_head_kv
            );
        }
        if self.sliding_window_pattern.len() != self.n_layer as usize {
            bail!(
                "inkling2: sliding_window_pattern has {} entries for {} layers",
                self.sliding_window_pattern.len(),
                self.n_layer
            );
        }
        if self.n_expert_used == 0 || self.n_expert_used > self.n_expert {
            bail!(
                "inkling2: expert_used_count {} is not in 1..={}",
                self.n_expert_used,
                self.n_expert
            );
        }
        if self.unpadded_vocab_size > self.vocab_size {
            bail!(
                "inkling2: unpadded_vocab_size {} exceeds vocab_size {}",
                self.unpadded_vocab_size,
                self.vocab_size
            );
        }
        for (name, v) in [
            ("embedding_length", self.d_embd),
            ("feed_forward_length", self.d_ff),
            ("expert_feed_forward_length", self.d_expert_ff),
            ("shortconv_kernel", self.shortconv_kernel),
        ] {
            if v == 0 {
                bail!("inkling2: {name} is zero");
            }
        }
        Ok(())
    }

    /// Output features of q / gate: `head_count * key_length` (6144 here).
    pub fn d_q(&self) -> u64 {
        self.n_head as u64 * self.key_len as u64
    }

    /// KV features: `head_count_kv * key_length` (1024 here).
    pub fn d_kv(&self) -> u64 {
        self.n_head_kv as u64 * self.key_len as u64
    }

    /// Value features: `head_count_kv * value_length` (1024 here).
    pub fn d_vo(&self) -> u64 {
        self.n_head_kv as u64 * self.value_len as u64
    }

    pub fn is_global(&self, layer: usize) -> bool {
        !self.sliding_window_pattern[layer]
    }

    pub fn n_global_layers(&self) -> usize {
        self.sliding_window_pattern.iter().filter(|w| !**w).count()
    }

    pub fn n_swa_layers(&self) -> usize {
        self.sliding_window_pattern.iter().filter(|w| **w).count()
    }
}

// ------------------------------------------------------------- split set

/// Resolve `path` to the ordered shard files of one GGUF set.
///
/// A **directory** is resolved by each member's own `split.no` / `split.count`,
/// never by filename: the subject set is `…-00001-of-00005.gguf` through
/// `…-00005-of-00005.gguf`, but a renamed set must still open, and a set with a
/// missing shard must not. Returns `(paths in split.no order, sum of each file's
/// declared tensor count)`.
///
/// A **file** opens alone when it declares no split, and resolves its parent
/// directory when it is one shard of a larger set.
fn resolve_split_set(path: &Path) -> Result<(Vec<PathBuf>, u64)> {
    if path.is_file() {
        let g = GgufFile::open(path).with_context(|| format!("opening {}", path.display()))?;
        match opt_u32(&g, "split.count") {
            Some(c) if c > 1 => {
                let dir = path.parent().unwrap_or_else(|| Path::new("."));
                return resolve_split_set(dir);
            }
            _ => return Ok((vec![path.to_path_buf()], g.n_tensors)),
        }
    }
    if !path.is_dir() {
        bail!("{}: not a GGUF file or a shard directory", path.display());
    }

    let mut files: Vec<PathBuf> = std::fs::read_dir(path)
        .with_context(|| format!("reading {}", path.display()))?
        .map(|e| e.map(|e| e.path()))
        .collect::<std::io::Result<_>>()?;
    files.retain(|p| p.extension().is_some_and(|e| e == "gguf"));
    files.sort();
    if files.is_empty() {
        bail!("{}: no *.gguf file in the shard directory", path.display());
    }

    // A directory holding one plain (non-split) GGUF is a one-file set.
    if files.len() == 1 {
        let g = GgufFile::open(&files[0])
            .with_context(|| format!("opening {}", files[0].display()))?;
        if opt_u32(&g, "split.count").is_none() {
            return Ok((files, g.n_tensors));
        }
    }

    let mut declared_count: Option<u32> = None;
    let mut declared_tensors: Option<u64> = None;
    let mut by_no: BTreeMap<u32, PathBuf> = BTreeMap::new();
    let mut actual_tensors = 0u64;
    for p in &files {
        let g = GgufFile::open(p).with_context(|| format!("opening {}", p.display()))?;
        let no = opt_u32(&g, "split.no").ok_or_else(|| {
            anyhow!(
                "{}: `split.no` is absent; a shard directory must declare its split",
                p.display()
            )
        })?;
        let count = opt_u32(&g, "split.count").ok_or_else(|| {
            anyhow!(
                "{}: `split.count` is absent; a shard directory must declare its split",
                p.display()
            )
        })?;
        let tensors = opt_u64(&g, "split.tensors.count").unwrap_or(g.n_tensors);
        match declared_count {
            Some(c) if c != count => bail!(
                "{}: split.count {count} disagrees with the set's {c}",
                p.display()
            ),
            Some(_) => {}
            None => declared_count = Some(count),
        }
        match declared_tensors {
            Some(t) if t != tensors => bail!(
                "{}: split.tensors.count {tensors} disagrees with the set's {t}",
                p.display()
            ),
            Some(_) => {}
            None => declared_tensors = Some(tensors),
        }
        if by_no.insert(no, p.clone()).is_some() {
            bail!("{}: duplicate split.no {no}", p.display());
        }
        actual_tensors += g.n_tensors;
    }

    let count = declared_count.ok_or_else(|| anyhow!("the shard set declares no split.count"))?;
    if count as usize != files.len() {
        bail!(
            "split set declares {count} shards but {} file(s) are present: a partial set must not be opened",
            files.len()
        );
    }
    let mut paths = Vec::with_capacity(count as usize);
    for i in 0..count {
        match by_no.get(&i) {
            Some(p) => paths.push(p.clone()),
            None => bail!("split set is missing split.no {i} of {count}"),
        }
    }
    if let Some(t) = declared_tensors {
        if actual_tensors != t {
            bail!(
                "split set declares {t} tensors but its files carry {actual_tensors}: a missing shard or a duplicate"
            );
        }
    }
    Ok((paths, actual_tensors))
}

// ------------------------------------------------------------------ model

/// An opened Inkling-2 split set: shape, vocabulary, and the tensor index.
pub struct InklingModel {
    shards: ShardedGguf,
    shape: InklingShape,
    vocab: Vocab,
    shard_bytes: u64,
}

impl InklingModel {
    pub fn open(path: &Path) -> Result<Self> {
        let (files, declared_tensors) = resolve_split_set(path)?;
        let shards = ShardedGguf::open_paths(&files)?;
        if shards.n_tensors() as u64 != declared_tensors {
            bail!(
                "the tensor index resolves {} unique names but the set declares {declared_tensors}: \
                 a duplicate or a missing tensor",
                shards.n_tensors()
            );
        }
        let g0 = shards.meta_gguf();
        let shape = InklingShape::from_gguf(g0)?;
        let vocab = Vocab::from_gguf(g0).context("inkling2: building the vocabulary")?;
        if vocab.n_vocab() as u64 != shape.unpadded_vocab_size as u64 {
            bail!(
                "inkling2: tokenizer carries {} ids but unpadded_vocab_size says {}",
                vocab.n_vocab(),
                shape.unpadded_vocab_size
            );
        }
        let shard_bytes = files
            .iter()
            .map(|p| {
                std::fs::metadata(p)
                    .map(|m| m.len())
                    .with_context(|| format!("stat {}", p.display()))
            })
            .collect::<Result<Vec<u64>>>()?
            .into_iter()
            .sum();
        let model = Self {
            shards,
            shape,
            vocab,
            shard_bytes,
        };
        model.check_tensors()?;
        Ok(model)
    }

    pub fn shape(&self) -> &InklingShape {
        &self.shape
    }

    pub fn vocab(&self) -> &Vocab {
        &self.vocab
    }

    pub fn shards(&self) -> &ShardedGguf {
        &self.shards
    }

    pub fn shard_bytes(&self) -> u64 {
        self.shard_bytes
    }

    pub fn n_tensors(&self) -> usize {
        self.shards.n_tensors()
    }

    /// Every tensor the shape says the graph will need, with the dims the shape
    /// derives. A count check afterwards catches a tensor the file carries that
    /// this contract does not know about, so a variant cannot slip an extra
    /// weight past the loader.
    fn check_tensors(&self) -> Result<()> {
        let req = |name: &str, dims: &[u64]| -> Result<()> {
            let Some(h) = self.shards.handle(name) else {
                bail!("inkling2: missing tensor `{name}`");
            };
            if h.dims.as_slice() != dims {
                bail!(
                    "inkling2: tensor `{name}` has dims {:?}, the shape requires {dims:?}",
                    h.dims
                );
            }
            Ok(())
        };

        let s = &self.shape;
        let d = s.d_embd as u64;
        let dq = s.d_q();
        let dkv = s.d_kv();
        let dvo = s.d_vo();
        let dexp = s.d_expert_ff as u64;
        let ne = s.n_expert as u64;
        let k = s.shortconv_kernel as u64;
        let v = s.vocab_size as u64;
        let rel = s.n_head as u64 * s.d_rel as u64;
        let rel_extent = s.rel_extent as u64;
        let n_head = s.n_head as u64;
        let d_rel = s.d_rel as u64;

        req("token_embd.weight", &[d, v])?;
        req("token_embd_norm.weight", &[d])?;
        req("output.weight", &[d, v])?;
        req("output_norm.weight", &[d])?;
        req("output_res_query.weight", &[d])?;

        let mut expected = 5usize;
        for i in 0..s.n_layer as usize {
            let b = |suffix: &str| format!("blk.{i}.{suffix}");
            req(&b("attn_q.weight"), &[d, dq])?;
            req(&b("attn_k.weight"), &[d, dkv])?;
            req(&b("attn_v.weight"), &[d, dvo])?;
            req(&b("attn_output.weight"), &[dq, d])?;
            req(&b("attn_gate.weight"), &[d, dq])?;
            req(&b("attn_rel.weight"), &[d, rel])?;
            req(&b("attn_rel_bias.weight"), &[d_rel, rel_extent])?;
            req(&b("attn_rel_clip.weight"), &[d_rel, n_head])?;
            req(&b("attn_q_clip.weight"), &[s.key_len as u64, n_head])?;
            req(&b("attn_sink_proj.weight"), &[d, n_head])?;
            req(&b("attn_post_conv.weight"), &[k, d])?;
            req(&b("attn_k_conv.weight"), &[k, dkv])?;
            req(&b("attn_v_conv.weight"), &[k, dvo])?;
            req(&b("ffn_gate_inp.weight"), &[d, ne])?;
            req(&b("ffn_gate_up_exps.weight"), &[2 * dexp, d, ne])?;
            req(&b("ffn_down_exps.weight"), &[dexp, d, ne])?;
            req(&b("ffn_norm.weight"), &[d])?;
            req(&b("ffn_post_conv.weight"), &[k, d])?;
            req(&b("ffn_res_query.weight"), &[d])?;
            req(&b("exp_probs_b.bias"), &[ne])?;
            // 20 shared tensors above.
            expected += 20;
            if i > 0 {
                if s.is_global(i) {
                    req(
                        &b("attn_res_query.weight"),
                        &[d, ATTENTION_RES_GLOBAL_GROUPS],
                    )?;
                } else {
                    req(&b("attn_res_query.weight"), &[d])?;
                }
                expected += 1;
            }
            if s.is_global(i) {
                // Global layers normalise q/k/v separately and project the
                // short convolution back to d_embd through `n_head_kv * k`
                // features; they carry NO single `attn_norm`.
                req(&b("attn_q_inp_norm.weight"), &[d])?;
                req(&b("attn_k_inp_norm.weight"), &[d])?;
                req(&b("attn_v_inp_norm.weight"), &[d])?;
                req(&b("attn_k_conv_proj.weight"), &[d, s.n_head_kv as u64 * k])?;
                req(&b("attn_v_conv_proj.weight"), &[d, s.n_head_kv as u64 * k])?;
                expected += 5;
                if self.shards.handle(&b("attn_norm.weight")).is_some() {
                    bail!("inkling2: global layer {i} carries `attn_norm`, which the shape says it must not");
                }
            } else {
                req(&b("attn_norm.weight"), &[d])?;
                expected += 1;
            }
        }
        if self.shards.n_tensors() != expected {
            bail!(
                "inkling2: the set carries {} tensors, the shape accounts for {expected}",
                self.shards.n_tensors()
            );
        }
        Ok(())
    }

    pub fn summary(&self) -> String {
        let s = &self.shape;
        format!(
            "inkling2 loader: {} layers, {} experts ({} used/token), {}-head/{}-kv attention at {}x{} \
             and a {}-token window on {} of {} layers, vocab {}/{} (padded), {} shards, {} tensors, {} B",
            s.n_layer,
            s.n_expert,
            s.n_expert_used,
            s.n_head,
            s.n_head_kv,
            s.key_len,
            s.value_len,
            s.sliding_window,
            s.n_swa_layers(),
            s.n_layer,
            self.vocab.n_vocab(),
            s.vocab_size,
            self.shards.paths().len(),
            self.shards.n_tensors(),
            self.shard_bytes,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ds4_engine::gguf::GgufType;

    fn meta() -> Vec<(String, MetaValue)> {
        let pat = (0..48).map(|i| i % 6 != 5).collect::<Vec<_>>();
        let b = |v: bool| MetaValue::Bool(v);
        vec![
            ("general.architecture".into(), MetaValue::String(ARCH.into())),
            ("inkling2.block_count".into(), MetaValue::U32(48)),
            ("inkling2.context_length".into(), MetaValue::U32(1_048_576)),
            ("inkling2.embedding_length".into(), MetaValue::U32(4608)),
            ("inkling2.feed_forward_length".into(), MetaValue::U32(2304)),
            ("inkling2.attention.head_count".into(), MetaValue::U32(48)),
            ("inkling2.attention.head_count_kv".into(), MetaValue::U32(8)),
            ("inkling2.attention.key_length".into(), MetaValue::U32(128)),
            ("inkling2.attention.value_length".into(), MetaValue::U32(128)),
            ("inkling2.attention.layer_norm_rms_epsilon".into(), MetaValue::F32(1e-6)),
            ("inkling2.expert_count".into(), MetaValue::U32(384)),
            ("inkling2.expert_used_count".into(), MetaValue::U32(8)),
            ("inkling2.expert_feed_forward_length".into(), MetaValue::U32(2304)),
            ("inkling2.expert_weights_scale".into(), MetaValue::F32(8.0)),
            ("inkling2.activation.situ_beta".into(), MetaValue::F32(4.0)),
            (
                "inkling2.activation.situ_linear_beta".into(),
                MetaValue::F32(25.0),
            ),
            ("inkling2.final_logit_softcapping".into(), MetaValue::F32(30.0)),
            ("inkling2.attention.sliding_window".into(), MetaValue::U32(1024)),
            (
                "inkling2.attention.sliding_window_pattern".into(),
                MetaValue::Array {
                    elem_type: GgufType::Bool,
                    len: pat.len() as u64,
                    values: pat.into_iter().map(b).collect(),
                },
            ),
            ("inkling2.d_rel".into(), MetaValue::U32(16)),
            ("inkling2.rel_extent".into(), MetaValue::U32(1024)),
            ("inkling2.rel_extent_swa".into(), MetaValue::U32(1024)),
            ("inkling2.shortconv_kernel".into(), MetaValue::U32(4)),
            ("inkling2.vocab_size".into(), MetaValue::U32(201_024)),
            ("inkling2.unpadded_vocab_size".into(), MetaValue::U32(200_058)),
            ("inkling2.log_scaling_n_floor".into(), MetaValue::U32(128_000)),
            ("inkling2.log_scaling_alpha".into(), MetaValue::F32(0.1)),
            ("inkling2.qk_clip_threshold".into(), MetaValue::F32(22.627_417)),
            ("inkling2.rel_clip_threshold".into(), MetaValue::F32(8.0)),
            ("inkling2.attn_res.block_size".into(), MetaValue::U32(6)),
            ("inkling2.attn_res_normalize_values".into(), b(true)),
            ("inkling2.mlp_gate_softcap".into(), MetaValue::F32(4.0)),
            ("inkling2.mlp_up_softcap".into(), MetaValue::F32(25.0)),
            ("inkling2.value_norm".into(), b(true)),
        ]
    }

    fn gguf(meta: Vec<(String, MetaValue)>) -> GgufFile {
        GgufFile {
            version: 3,
            n_tensors: 0,
            n_meta_kv: meta.len() as u64,
            meta,
            tensors: Vec::new(),
            tensor_table_offset: 0,
            tensor_data_offset: 0,
            file_size: 0,
        }
    }

    #[test]
    fn the_subject_header_derives_the_tensor_dims_the_set_carries() {
        let s = InklingShape::from_gguf(&gguf(meta())).unwrap();
        assert_eq!(s.n_layer, 48);
        assert_eq!(s.n_global_layers(), 8);
        assert_eq!(s.n_swa_layers(), 40);
        assert_eq!(s.d_q(), 6144);
        assert_eq!(s.d_kv(), 1024);
        assert_eq!(s.d_vo(), 1024);
        assert_eq!(s.n_head as u64 * s.d_rel as u64, 768);
        assert_eq!(
            s.n_head_kv as u64 * s.shortconv_kernel as u64,
            32,
            "attn_k_conv_proj's second dim"
        );
    }

    #[test]
    fn a_pattern_that_does_not_cover_every_layer_is_refused() {
        let mut m = meta();
        if let Some((_, MetaValue::Array { len, values, .. })) =
            m.iter_mut().find(|(k, _)| k == "inkling2.attention.sliding_window_pattern")
        {
            values.pop();
            *len -= 1;
        }
        let err = InklingShape::from_gguf(&gguf(m)).unwrap_err().to_string();
        assert!(err.contains("sliding_window_pattern"), "{err}");
    }
}
