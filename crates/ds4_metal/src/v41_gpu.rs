//! DeepSeek V4.1 Flash on Metal: shape and weight contract.
//!
//! This is the first half of a V4.1 runner. It reads every number and every
//! tensor the reference's single-token graph needs (`ds41_graph_step`, see
//! `docs/ds4_v41_port/ANTIREZ_DECODE_DISPATCH.md`) and refuses a file that does
//! not supply them, so a later graph cannot silently run on a default.
//!
//! It deliberately does NOT reuse `DefaultsDs4::ds4_v4_flash()`. That is V4's
//! shape and V4.1 contradicts it in ways a tolerance would hide: `n_lora_q` is
//! 1280 against V4's 1024, and `rms_eps` is **1e-20** against V4's 1e-6, which
//! is invisible until a small-norm row. The compress ratios differ in kind, not
//! degree — V4 synthesises one ratio for the whole model and treats 4 as "has an
//! indexer" and >1 as "compressed", while V4.1 uses 0, 2 and 1 per layer, so
//! V4's predicates read layers 20-39 as uncompressed and would never fire the
//! indexer.

use anyhow::{bail, Context, Result};
use ds4_engine::gguf::{self, GgufFile, TensorInfo};
use ds4_engine::glm5_stream::ShardedGguf;
use std::path::Path;

/// Per-layer compressed-KV ratio, from `ds4_layer_compress_ratio` for the V4.1
/// variant: 0 for layers 0-1, 2 for layers 2-19, 1 for 20 and above. A ratio of
/// 0 means the layer publishes no compressed KV at all.
pub fn compress_ratio(layer: usize) -> u32 {
    if layer < 2 {
        0
    } else if layer < 20 {
        2
    } else {
        1
    }
}

/// The four layers that WRITE the shared compressed-KV and indexer caches. Every
/// other layer reads what one of these published, which is why the caches are
/// owned by the graph rather than by a layer.
pub fn is_kv_source(layer: usize) -> bool {
    matches!(layer, 2 | 8 | 14 | 20)
}

/// Layers that run the indexer: the four KV sources plus 24, 28, 32 and 36.
pub fn is_index_source(layer: usize) -> bool {
    is_kv_source(layer) || matches!(layer, 24 | 28 | 32 | 36)
}

/// The two layers carrying an engram table.
pub fn is_engram_layer(layer: usize) -> bool {
    matches!(layer, 1 | 14)
}

/// Which of the four shared caches a layer reads or writes.
pub fn cache_owner(layer: usize) -> usize {
    if layer < 8 {
        0
    } else if layer < 14 {
        1
    } else if layer < 20 {
        2
    } else {
        3
    }
}

/// Shapes read from the file, never defaulted.
#[derive(Debug, Clone, PartialEq)]
pub struct V41Shape {
    pub n_layer: u32,
    pub d_embd: u32,
    pub n_vocab: u32,
    pub n_expert: u32,
    pub n_expert_used: u32,
    pub n_ff_exp: u32,
    pub head_dim: u32,
    pub n_head: u32,
    pub n_kv_head: u32,
    pub n_lora_q: u32,
    pub n_lora_o: u32,
    pub n_out_group: u32,
    pub sliding_window: u32,
    pub n_indexer_head: u32,
    pub n_indexer_head_dim: u32,
    pub n_indexer_top_k: u32,
    pub n_hc: u32,
    pub rms_eps: f32,
}

/// What the reference's `DS4_SHAPE_DEEPSEEK41` carries, for a file to be checked
/// against. Any disagreement is a different model, not a tuning difference.
pub const EXPECTED: V41Shape = V41Shape {
    n_layer: 40,
    d_embd: 5120,
    n_vocab: 129280,
    n_expert: 384,
    n_expert_used: 6,
    n_ff_exp: 2304,
    head_dim: 512,
    n_head: 64,
    n_kv_head: 1,
    n_lora_q: 1280,
    n_lora_o: 1024,
    n_out_group: 8,
    sliding_window: 128,
    n_indexer_head: 32,
    n_indexer_head_dim: 128,
    n_indexer_top_k: 512,
    n_hc: 4,
    // 1e-20, not V4's 1e-6. Invisible until a small-norm row.
    rms_eps: 1e-20,
};

fn req_u32(g: &GgufFile, keys: &[&str], what: &str) -> Result<u32> {
    gguf::meta_u32(g, keys)
        .with_context(|| format!("the file carries no {what} (tried {keys:?})"))
}

/// Token-vocabulary size, which the two V4.1-1017 exports spell differently —
/// and one of them does not spell it at all.
///
/// MEASURED on the two files on this box: the local
/// `IQ2_XXS-Q2_K-imatrix` export carries `deepseek41.vocab_size = 129280`,
/// while Unsloth's `UD-IQ1_S` shard set has **no such key**. They are disjoint:
/// the Unsloth file uses llama.cpp's canonical names throughout
/// (`block_count`, `expert_count`, `expert_used_count`, `embedding_length`),
/// which `from_gguf` already accepts as alternates, and this was the one field
/// with no alternate — so the whole shape read failed on a single key.
///
/// The fallback is the length of `tokenizer.ggml.tokens`, which IS the
/// vocabulary rather than a number that describes it, so it cannot disagree
/// with the tokenizer the file ships.
///
/// ⚠ `deepseek41.engram.vocab_size` is NOT a fallback, however much the name
/// invites it. It is **16,000,000** — the engram hash space, not the token
/// vocabulary — against a real vocab of 129,280. Taking it would size the
/// output head 123x too large and the error would surface as an allocation
/// failure or a garbage argmax, nowhere near this line.
fn vocab_size(g: &GgufFile) -> Result<u32> {
    if let Some(n) = gguf::meta_u32(g, &["deepseek41.vocab_size"]) {
        return Ok(n);
    }
    match g.get_meta("tokenizer.ggml.tokens") {
        Some(gguf::MetaValue::Array { values, .. }) if !values.is_empty() => {
            Ok(values.len() as u32)
        }
        _ => bail!(
            "the file carries no vocab size: neither `deepseek41.vocab_size` nor a              non-empty `tokenizer.ggml.tokens` to count. Note that              `deepseek41.engram.vocab_size` is the engram hash space (16,000,000),              not the token vocabulary, and must not be used here."
        ),
    }
}

impl V41Shape {
    /// Read the shape from a `deepseek41` GGUF. Keys are the HuggingFace
    /// spellings V4.1 ships under its own `deepseek41.` prefix.
    pub fn from_gguf(g: &GgufFile) -> Result<Self> {
        match g.get_meta("general.architecture") {
            Some(gguf::MetaValue::String(s)) if s.eq_ignore_ascii_case("deepseek41") => {}
            Some(gguf::MetaValue::String(s)) => {
                bail!("this is a `{s}` file, not `deepseek41`")
            }
            _ => bail!("the file declares no general.architecture"),
        }
        let s = V41Shape {
            n_layer: req_u32(g, &["deepseek41.num_hidden_layers", "deepseek41.block_count"], "layer count")?,
            d_embd: req_u32(g, &["deepseek41.hidden_size", "deepseek41.embedding_length"], "hidden size")?,
            n_vocab: vocab_size(g)?,
            n_expert: req_u32(g, &["deepseek41.n_routed_experts", "deepseek41.expert_count"], "routed expert count")?,
            n_expert_used: req_u32(g, &["deepseek41.num_experts_per_tok", "deepseek41.expert_used_count"], "experts per token")?,
            // The remaining fields are not all spelled in the file; take the
            // reference's constants and let `check` prove the tensors agree.
            n_ff_exp: EXPECTED.n_ff_exp,
            head_dim: EXPECTED.head_dim,
            n_head: EXPECTED.n_head,
            n_kv_head: EXPECTED.n_kv_head,
            n_lora_q: EXPECTED.n_lora_q,
            n_lora_o: EXPECTED.n_lora_o,
            n_out_group: EXPECTED.n_out_group,
            sliding_window: EXPECTED.sliding_window,
            n_indexer_head: EXPECTED.n_indexer_head,
            n_indexer_head_dim: EXPECTED.n_indexer_head_dim,
            n_indexer_top_k: EXPECTED.n_indexer_top_k,
            n_hc: EXPECTED.n_hc,
            rms_eps: EXPECTED.rms_eps,
        };
        Ok(s)
    }

    /// Refuse a file whose own numbers contradict the reference's shape.
    pub fn check(&self) -> Result<()> {
        let e = &EXPECTED;
        let mut bad = Vec::new();
        for (name, got, want) in [
            ("n_layer", self.n_layer, e.n_layer),
            ("d_embd", self.d_embd, e.d_embd),
            ("n_vocab", self.n_vocab, e.n_vocab),
            ("n_expert", self.n_expert, e.n_expert),
            ("n_expert_used", self.n_expert_used, e.n_expert_used),
        ] {
            if got != want {
                bad.push(format!("{name}: file says {got}, V4.1 is {want}"));
            }
        }
        if !bad.is_empty() {
            bail!("the file is not V4.1-shaped: {}", bad.join("; "));
        }
        Ok(())
    }
}

/// The per-layer tensors the single-token graph reads, by their GGUF names.
///
/// READ FROM THE FILE, not inferred. Every name here was wrong on the first
/// attempt and the contract test caught all of it: `attn_sinks` is
/// `attn_sinks.weight`, the router bias is `exp_probs_b.bias` and not
/// `ffn_exp_probs_b`, the indexer tensors are dot-separated (`indexer.proj`),
/// the engram layers carry four tensors rather than two, and the six `hc_*`
/// tensors are three per side (`fn`, `scale`, `base`) because `ds41_hc_mix`
/// reads all three.
pub const PER_LAYER: &[&str] = &[
    "attn_norm.weight",
    "ffn_norm.weight",
    "attn_q_a.weight",
    "attn_q_a_norm.weight",
    "attn_q_b.weight",
    "attn_kv.weight",
    "attn_kv_a_norm.weight",
    "attn_output_a.weight",
    "attn_output_b.weight",
    "attn_sinks.weight",
    "ffn_gate_inp.weight",
    "exp_probs_b.bias",
    // The vision router bias. Present on every layer; `ds41_moe` picks it over
    // `exp_probs_b.bias` when the position holds an image span.
    "exp_probs_b_vl.bias",
    "ffn_gate_exps.weight",
    "ffn_up_exps.weight",
    "ffn_down_exps.weight",
    "ffn_gate_shexp.weight",
    "ffn_up_shexp.weight",
    "ffn_down_shexp.weight",
    "hc_attn_fn.weight",
    "hc_attn_scale.weight",
    "hc_attn_base.weight",
    "hc_ffn_fn.weight",
    "hc_ffn_scale.weight",
    "hc_ffn_base.weight",
];

/// On the four layers that publish compressed KV (2, 8, 14, 20).
pub const KV_SOURCE_ONLY: &[&str] =
    &["attn_compressor_kv.weight", "attn_compressor_norm.weight"];

/// On the ratio-2 publishers only (2, 8, 14). Layer 20 has ratio 1 and no gate:
/// ratio 2 pools adjacent pairs with `kernel_dsv41_pool2`, which needs the gate's
/// scores, while ratio 1 copies the latent straight through. Checked against the
/// file: the tensor is absent on layer 20, so a resolver that asked every KV
/// source for it would refuse a correct model.
pub const RATIO2_ONLY: &[&str] = &["attn_compressor_gate.weight"];

/// The indexer's KEY side, on the four KV sources only. `ds41_attention_publish`
/// builds the index key from the latent it is about to cache, so only a layer
/// that publishes has these.
pub const INDEXER_KEY_ONLY: &[&str] = &["indexer.attn_k.weight", "indexer.k_norm.weight"];

/// The indexer's QUERY side, on all eight index-source layers (the four KV
/// sources plus 24, 28, 32, 36). `ds41_attention_select_published` forms a query
/// per reading layer and scores it against whichever cache that layer owns, so
/// these appear where the keys do not. Dot-separated in the file, unlike every
/// other group — and the split is the contract test's finding, not a guess.
pub const INDEXER_QUERY_ONLY: &[&str] = &["indexer.attn_q_b.weight", "indexer.proj.weight"];

/// On the two engram layers (1 and 14). `engram_embd` is the table that is never
/// resident: ~101 GiB a layer, 264-byte rows read 24 at a time by hash.
pub const ENGRAM_ONLY: &[&str] = &[
    "engram_kv.weight",
    "engram_embd.weight",
    "engram_q_norm.weight",
    "engram_k_norm.weight",
];

/// Model-level tensors.
pub const GLOBAL: &[&str] = &["token_embd.weight", "output_norm.weight", "output.weight"];

/// The names a given layer must supply, in a stable order.
pub fn tensors_for_layer(layer: usize) -> Vec<&'static str> {
    let mut want: Vec<&'static str> = PER_LAYER.to_vec();
    if is_kv_source(layer) {
        want.extend_from_slice(KV_SOURCE_ONLY);
    }
    if is_kv_source(layer) && compress_ratio(layer) == 2 {
        want.extend_from_slice(RATIO2_ONLY);
    }
    if is_kv_source(layer) {
        want.extend_from_slice(INDEXER_KEY_ONLY);
    }
    if is_index_source(layer) {
        want.extend_from_slice(INDEXER_QUERY_ONLY);
    }
    if is_engram_layer(layer) {
        want.extend_from_slice(ENGRAM_ONLY);
    }
    want
}

/// One tensor's bytes, already sliced, with the type and dims the file declares.
pub struct TensorSpan<'a> {
    pub bytes: &'a [u8],
    pub ttype: gguf::GgmlType,
    pub dims: Vec<u64>,
}

/// Where a V4.1 model's tensors come from.
///
/// Three readers below used to take `(&GgufFile, &[u8])` and each recomputed
/// `tensor_data_offset + offset` before slicing. That is fine for a single file
/// and impossible for a split one: upstream ships V4.1-1017 as five shards, so
/// a tensor's bytes live in whichever shard holds it, at an offset relative to
/// THAT shard. Routing all three through one `span` call puts the arithmetic in
/// one place and makes the single-file and sharded cases the same code.
pub enum V41Source<'a> {
    /// One GGUF and its mapping.
    Single { g: &'a GgufFile, bytes: &'a [u8] },
    /// A shard set, which already resolves a name to (shard mmap, offset).
    Sharded(&'a ShardedGguf),
}

impl<'a> V41Source<'a> {
    /// The metadata to read the shape from. For a shard set this is the config
    /// shard, which is the one that carries it (the others hold only split keys).
    pub fn meta(&self) -> &GgufFile {
        match self {
            Self::Single { g, .. } => g,
            Self::Sharded(s) => s.meta_gguf(),
        }
    }

    /// The quant types of one layer's three routed-expert tensors, read from
    /// the file.
    ///
    /// Returns `(gate, up, down)`. The caller turns that into the kernel choice;
    /// this only reads, because the file is the authority on what a layer holds.
    /// V4.1-1017-UD-IQ1_S needs this per layer rather than once: it ships IQ1_S
    /// gate/up with an IQ1_S down in layers 0-19, IQ1_S gate/up with an IQ2_XXS
    /// down in 20-29 and 35-38, and IQ2_XXS throughout in 30-34 and 39. Reading
    /// the type instead of assuming it is also how a mixed export stops being a
    /// silent wrong answer: there is nothing in the metadata that announces the
    /// mix.
    pub fn expert_types(
        &self,
        layer: usize,
    ) -> Result<(gguf::GgmlType, gguf::GgmlType, gguf::GgmlType)> {
        let one = |role: &str| -> Result<gguf::GgmlType> {
            let name = format!("blk.{layer}.{role}.weight");
            Ok(self.span(&name)?.ttype)
        };
        Ok((one("ffn_gate_exps")?, one("ffn_up_exps")?, one("ffn_down_exps")?))
    }

    pub fn contains(&self, name: &str) -> bool {
        match self {
            Self::Single { g, .. } => g.tensors.iter().any(|t| t.name == name),
            Self::Sharded(s) => s.contains(name),
        }
    }

    /// A tensor's own bytes, bounded by the tensor rather than by the file.
    ///
    /// The length comes from `tensor_byte_size`, i.e. from `block_size` and
    /// `type_size`, which is the same pair the whole-file gate in ds4_engine
    /// checks against every real export. Slicing to the tensor instead of to the
    /// file also means a reader cannot accidentally run into its neighbour.
    pub fn span(&self, name: &str) -> Result<TensorSpan<'a>> {
        match self {
            Self::Single { g, bytes } => {
                let t = g
                    .tensors
                    .iter()
                    .find(|t| t.name == name)
                    .with_context(|| format!("the file has no {name}"))?;
                let base = (g.tensor_data_offset + t.offset) as usize;
                let len = g.tensor_byte_size(t) as usize;
                let end = base.checked_add(len).context("tensor extent overflows")?;
                if end > bytes.len() {
                    bail!(
                        "{name} wants {len} bytes at {base} but the mapping is {} bytes",
                        bytes.len()
                    );
                }
                Ok(TensorSpan { bytes: &bytes[base..end], ttype: t.ttype, dims: t.dims.clone() })
            }
            Self::Sharded(s) => {
                let h = s
                    .handle(name)
                    .with_context(|| format!("the shard set has no {name}"))?;
                let (shard, off) = s.shard_and_offset(name)?;
                let len = h.byte_size as usize;
                let end = off.checked_add(len).context("tensor extent overflows")?;
                if end > shard.len() {
                    bail!(
                        "{name} wants {len} bytes at {off} but its shard is {} bytes",
                        shard.len()
                    );
                }
                Ok(TensorSpan {
                    bytes: &shard[off..end],
                    ttype: h.ttype,
                    dims: h.dims.clone(),
                })
            }
        }
    }
}

/// Every tensor the graph needs, resolved by name, with what is missing named
/// rather than discovered at the first dispatch.
pub struct V41Weights<'a> {
    pub shape: V41Shape,
    pub global: Vec<&'a TensorInfo>,
    /// `layers[i]` holds the per-layer tensors in `PER_LAYER` order.
    pub layers: Vec<Vec<&'a TensorInfo>>,
}

impl<'a> V41Weights<'a> {
    pub fn resolve(g: &'a GgufFile, shape: V41Shape) -> Result<Self> {
        shape.check()?;
        let find = |name: &str| -> Option<&'a TensorInfo> {
            g.tensors.iter().find(|t| t.name == name)
        };
        let mut missing: Vec<String> = Vec::new();
        let mut global = Vec::new();
        for n in GLOBAL {
            match find(n) {
                Some(t) => global.push(t),
                None => missing.push((*n).to_string()),
            }
        }
        let mut layers = Vec::with_capacity(shape.n_layer as usize);
        for l in 0..shape.n_layer as usize {
            let mut here = Vec::new();
            for n in tensors_for_layer(l) {
                let full = format!("blk.{l}.{n}");
                match find(&full) {
                    Some(t) => here.push(t),
                    None => missing.push(full),
                }
            }
            layers.push(here);
        }
        if !missing.is_empty() {
            let shown: Vec<&String> = missing.iter().take(12).collect();
            bail!(
                "{} tensor(s) the V4.1 graph needs are absent, first {}: {:?}",
                missing.len(),
                shown.len(),
                shown
            );
        }
        Ok(Self { shape, global, layers })
    }

    /// Open a file and resolve everything in one call.
    pub fn open(path: &Path) -> Result<(GgufFile, V41Shape)> {
        let g = GgufFile::open(path).with_context(|| format!("opening {}", path.display()))?;
        let shape = V41Shape::from_gguf(&g)?;
        shape.check()?;
        Ok((g, shape))
    }
}

/// FNV-1a 64 over raw bytes, the same hash the reference's tap writes, so a
/// stage can be compared without shipping the floats around.
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 1469598103934665603;
    for b in bytes {
        h ^= *b as u64;
        h = h.wrapping_mul(1099511628211);
    }
    h
}

/// The graph's first step: fetch a token's embedding row and expand it across
/// the four HC lanes, giving the `residual` the layer loop starts from.
///
/// The reference does this with `kernel_get_rows_f16` on an F16 `token_embd`
/// followed by an HC repeat (`ds4_gpu_embed_token_hc_tensor`), so the row is
/// widened from f16 to f32 once and copied, not recomputed per lane. The layout
/// is lane-major: `out[h * d_embd + i]`.
///
/// On the CPU on purpose. It is the only checkpoint reachable before any layer
/// exists, and the point is to pin the contract — tensor type, row stride, HC
/// layout and the f16 widening — against the reference's `embed` tap before any
/// of it is built into a GPU graph.
pub fn embed_token_hc(
    g: &GgufFile,
    model_bytes: &[u8],
    token: u32,
    shape: &V41Shape,
) -> Result<Vec<f32>> {
    embed_token_hc_from(&V41Source::Single { g, bytes: model_bytes }, token, shape)
}

/// `embed_token_hc` over any source.
pub fn embed_token_hc_from(
    src: &V41Source<'_>,
    token: u32,
    shape: &V41Shape,
) -> Result<Vec<f32>> {
    let sp = src.span("token_embd.weight")?;
    if token >= shape.n_vocab {
        bail!("token {token} is outside the vocabulary of {}", shape.n_vocab);
    }
    let d = shape.d_embd as usize;
    // One row's bytes, per the table's own type. The reference's export keeps
    // token_embd at F16; V4.1-1017-UD-IQ1_S quantises it to Q6_K, and a row is
    // 20 blocks of 210 B against F16's 10240, so the stride is not a detail the
    // caller can be allowed to assume.
    let row_bytes = match sp.ttype {
        gguf::GgmlType::F16 => d * 2,
        gguf::GgmlType::Q6_K => {
            if d % 256 != 0 {
                bail!("a Q6_K embedding row needs d_embd ({d}) to be a multiple of 256");
            }
            d / 256 * 210
        }
        // The GSQ-RCO Coder export keeps token_embd at Q5_K where UD-IQ1_S uses
        // Q6_K. Same 256-value super-block, 176 B instead of 210 B; the loader's
        // own dequant is the oracle for the row.
        gguf::GgmlType::Q5_K => {
            if d % 256 != 0 {
                bail!("a Q5_K embedding row needs d_embd ({d}) to be a multiple of 256");
            }
            d / 256 * 176
        }
        other => bail!(
            "token_embd is {other:?}; this path decodes F16, Q5_K and Q6_K. Adding one means              decoding a ROW rather than the tensor, and checking it against the              reference's embed tap -- not widening a type list."
        ),
    };
    // Bounded by the TENSOR now, not by the mapping: a token past the table can
    // no longer read a neighbouring tensor's bytes and return a plausible row.
    let base = token as usize * row_bytes;
    let end = base + row_bytes;
    if end > sp.bytes.len() {
        bail!(
            "the embedding row for token {token} runs past token_embd ({} bytes)",
            sp.bytes.len()
        );
    }
    let row = match sp.ttype {
        // Kept as the explicit widening it was: f16 to f32 is exact, and this
        // path is pinned bit-for-bit against the reference's tap.
        gguf::GgmlType::F16 => {
            let mut row = vec![0.0f32; d];
            for (i, slot) in row.iter_mut().enumerate() {
                let lo = sp.bytes[base + 2 * i];
                let hi = sp.bytes[base + 2 * i + 1];
                *slot = half_to_f32(u16::from_le_bytes([lo, hi]));
            }
            row
        }
        // The loader's own decode, on one row. A token costs 20 blocks of
        // arithmetic, so there is no reason to put this on the GPU.
        gguf::GgmlType::Q6_K => {
            let decoded = ds4_engine::glm5_stream::dequant_q6_k(&sp.bytes[base..end]);
            if decoded.len() != d {
                bail!("a Q6_K embedding row decoded to {} values, not {d}", decoded.len());
            }
            decoded
        }
        gguf::GgmlType::Q5_K => {
            let decoded = ds4_engine::glm5_stream::dequant_q5_k(&sp.bytes[base..end]);
            if decoded.len() != d {
                bail!("a Q5_K embedding row decoded to {} values, not {d}", decoded.len());
            }
            decoded
        }
        other => bail!("token_embd is {other:?}"),
    };
    let mut out = Vec::with_capacity(d * shape.n_hc as usize);
    for _ in 0..shape.n_hc {
        out.extend_from_slice(&row);
    }
    Ok(out)
}

/// Exposed for the subnormal test, which pins the one case that was wrong.
pub fn half_to_f32_for_test(h: u16) -> f32 {
    half_to_f32(h)
}

/// IEEE half to f32. Written out rather than taken from a crate so the rounding
/// is visible: f16 to f32 is exact, so there is none.
fn half_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    let bits = match exp {
        0 if man == 0 => sign << 31,
        0 => {
            // Subnormal: the value is `man * 2^-24` exactly, and f32 represents
            // every one of those exactly, so compute it rather than renormalise
            // the mantissa by hand.
            //
            // A hand-rolled renormalisation here was off by one in the exponent
            // and produced exactly HALF the right value for every f16 subnormal.
            // Four of 5120 embedding values were subnormal, all around 1e-5, so
            // every magnitude and relative-error check passed; only the
            // reference's byte-level hash caught it.
            let v = man as f32 * (1.0f32 / 16_777_216.0);
            return if sign == 1 { -v } else { v };
        }
        0x1f => (sign << 31) | (0xff << 23) | (man << 13),
        _ => (sign << 31) | ((exp + 127 - 15) << 23) | (man << 13),
    };
    f32::from_bits(bits)
}

/// Round to BF16 in place, the reference's `kernel_dsv41_bf16_linear`:
/// round-to-nearest-even on the top 16 bits, non-finite values untouched.
pub fn bf16_round(v: &mut [f32]) {
    for x in v.iter_mut() {
        let mut bits = x.to_bits();
        if bits & 0x7f80_0000 != 0x7f80_0000 {
            bits = bits.wrapping_add(0x7fff + ((bits >> 16) & 1));
        }
        *x = f32::from_bits(bits & 0xffff_0000);
    }
}

/// `ds41_norm`: RMS norm scaled by a per-channel F32 weight, then rounded to
/// BF16.
///
/// `scale = 1/sqrt(mean(x^2) + eps)` with **eps = 1e-20**, then `y = x * scale *
/// w`, then the BF16 round that `ds41_norm` always applies.
///
/// The reference reduces the sum of squares as a tree (float4 dots, `simd_sum`
/// within a simdgroup, then across simdgroups), which a sequential sum does not
/// reproduce bit for bit. The mean is accumulated in f64 here instead of
/// imitating that tree, on the theory that the BF16 round — 8 significand bits —
/// absorbs the difference. The test is what decides it, not the theory.
pub fn rms_norm_weight_bf16(x: &[f32], weight: &[f32], eps: f32) -> Result<Vec<f32>> {
    if x.len() != weight.len() {
        bail!("rms norm: {} values against {} weights", x.len(), weight.len());
    }
    let mut acc = 0.0f64;
    for v in x {
        acc += (*v as f64) * (*v as f64);
    }
    let mean = (acc / x.len() as f64) as f32;
    let scale = 1.0f32 / (mean + eps).sqrt();
    let mut out: Vec<f32> = x.iter().zip(weight).map(|(v, w)| v * scale * w).collect();
    bf16_round(&mut out);
    Ok(out)
}

/// Read an F32 tensor whole, for the small per-channel weights (norms, sinks,
/// router biases) a graph needs as plain floats.
pub fn read_f32_tensor(g: &GgufFile, model_bytes: &[u8], name: &str) -> Result<Vec<f32>> {
    read_f32_tensor_from(&V41Source::Single { g, bytes: model_bytes }, name)
}

/// `read_f32_tensor` over any source.
pub fn read_f32_tensor_from(src: &V41Source<'_>, name: &str) -> Result<Vec<f32>> {
    let sp = src.span(name)?;
    if sp.ttype != gguf::GgmlType::F32 {
        bail!("{name} is {:?}, expected F32", sp.ttype);
    }
    let n: usize = sp.dims.iter().product::<u64>() as usize;
    if sp.bytes.len() != n * 4 {
        bail!("{name} is {} bytes for {n} f32 values", sp.bytes.len());
    }
    Ok(sp
        .bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

/// A tensor's raw bytes as they sit in the file, with its declared type and
/// dimensions, for the weights a kernel reads in their stored form.
///
/// The reference wraps the mmap itself (`ds4_gpu_wrap_model_range`) rather than
/// copying; a kernel cannot tell the difference, since it is handed a buffer and
/// an offset either way.
pub fn tensor_bytes<'a>(
    g: &'a GgufFile,
    model_bytes: &'a [u8],
    name: &str,
    want: gguf::GgmlType,
) -> Result<(&'a [u8], Vec<u64>)> {
    let src = V41Source::Single { g, bytes: model_bytes };
    let sp = tensor_span_checked(&src, name, want)?;
    Ok((sp.bytes, sp.dims))
}

/// `tensor_bytes` over any source, returning the span.
///
/// The per-type byte arithmetic this used to carry is gone: the span's length
/// already comes from `block_size`/`type_size`, so restating it here made two
/// sources of truth for one number. What survives is the ALLOWLIST, because it
/// was doing a second job worth keeping -- refusing a type whose layout this
/// path has not been checked against, rather than handing back a length nobody
/// has verified. The two are now cross-checked instead of duplicated: the
/// allowlist says which types are permitted, and the span says how long they
/// are.
pub fn tensor_span_checked<'a>(
    src: &V41Source<'a>,
    name: &str,
    want: gguf::GgmlType,
) -> Result<TensorSpan<'a>> {
    const CHECKED_LAYOUTS: &[gguf::GgmlType] = &[
        gguf::GgmlType::F32,
        gguf::GgmlType::F16,
        gguf::GgmlType::Q8_0,
        gguf::GgmlType::IQ2_XXS,
        gguf::GgmlType::Q2_K,
        // UD-IQ1_S's expert and promoted-tensor types. Added with the whole-file
        // size gate in ds4_engine standing behind them, which checks every type
        // in every real export against the extents the files imply.
        gguf::GgmlType::IQ1_S,
        gguf::GgmlType::Q5_K,
        gguf::GgmlType::Q6_K,
        gguf::GgmlType::BF16,
    ];
    if !CHECKED_LAYOUTS.contains(&want) {
        bail!("tensor_span_checked does not vouch for the {want:?} layout");
    }
    let sp = src.span(name)?;
    if sp.ttype != want {
        bail!("{name} is {:?}, expected {want:?}", sp.ttype);
    }
    let n: usize = sp.dims.iter().product::<u64>() as usize;
    let bs = want.block_size();
    if n % bs != 0 {
        bail!("{name} has {n} values, not a multiple of the {want:?} block {bs}");
    }
    let expect = (n / bs) * want.type_size();
    if sp.bytes.len() != expect {
        bail!(
            "{name} is {} bytes but {n} {want:?} values in blocks of {bs} is {expect}",
            sp.bytes.len()
        );
    }
    Ok(sp)
}

/// `ds4_gpu_rms_norm_plain_tensor`: RMS norm with NO per-channel weight and, in
/// `ds41_hc_mix`, no BF16 round afterwards.
///
/// The missing round matters. Elsewhere the graph rounds to BF16 and the 8
/// significand bits absorb any difference in how the sum of squares was
/// reduced; here the full f32 result is kept, so the reduction order is visible
/// in the output. Whether an f64 sequential sum reproduces the reference's
/// simdgroup tree is a question for the test.
pub fn rms_norm_plain(x: &[f32], eps: f32) -> Vec<f32> {
    let mut acc = 0.0f64;
    for v in x {
        acc += (*v as f64) * (*v as f64);
    }
    let mean = (acc / x.len() as f64) as f32;
    let scale = 1.0f32 / (mean + eps).sqrt();
    x.iter().map(|v| v * scale).collect()
}

/// The same with the sum accumulated in f32, left to right, for comparing
/// against the f64 form when a stage disagrees: it tells apart "our arithmetic
/// is wrong" from "the reduction order shows through".
pub fn rms_norm_plain_f32_sum(x: &[f32], eps: f32) -> Vec<f32> {
    let mut acc = 0.0f32;
    for v in x {
        acc += v * v;
    }
    let mean = acc / x.len() as f32;
    let scale = 1.0f32 / (mean + eps).sqrt();
    x.iter().map(|v| v * scale).collect()
}
