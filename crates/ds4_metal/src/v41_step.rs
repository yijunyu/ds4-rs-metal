//! One V4.1 decode step: all forty layers, embedding to logits.
//!
//! This walk used to live only in `tests/v41_forward.rs`, which meant the engine
//! had every stage and no driver — the thing that actually runs a token existed
//! only inside a test, so nothing but that test could run one. Moving it here is
//! what lets a second caller (a different export, a different quantisation, a
//! server) run the same graph instead of a second copy of it.
//!
//! Two things make the move more than a cut and paste.
//!
//! **Every weight is read by TYPE.** The test hardcoded `f16(...)` and `q8(...)`
//! per tensor, which is right for the export it was written against and wrong in
//! general: V4.1-1017-UD-IQ1_S puts the HC folds at F32, `engram_kv` and the
//! shared expert at Q6_K, the attention projections at Q5_K/Q6_K, the compressor
//! and indexer projections at BF16, and the head at Q6_K. Each of those was a
//! `panic!` in the old accessor. The type comes from the file.
//!
//! **Two fused kernels are Q8_0-only.** `attention_output_low_q8` and the Q8_0
//! shared-expert matvecs have no K-quant counterpart, so this routes to them when
//! the weight is Q8_0 and to the plain matvec otherwise. The fixture export takes
//! the fused path and is still checked bit-for-bit against it; a K-quant export
//! takes the general one. Saying which path ran matters, so [`StepReport`]
//! records it.
//!
//! The per-stage assertions the old test interleaved are preserved through
//! [`StepTap`]: the walk reports each stage and the caller decides what to do
//! with it. That keeps the property that made the test worth having — a
//! divergence names a layer and a stage rather than a logit hash.

use crate::v41_bridge::carry;
use crate::v41_bridge::{
    phase_on, AttentionDecode, AttnOutLow, CompressorPublish, ExpertSpan, GatherKv, IndexerChain,
    MoeExpertQuant, MoeTail, PlainWeight, RoutedMoe, RouterAfter, RouterLogits,
    SharedExpertWeights, V41Bridge, PHASE_ATTN_HEADS, PHASE_ATTN_OUT, PHASE_COMPRESSOR,
    PHASE_GATHER, PHASE_INDEXER, PHASE_MOE_TAIL, PHASE_ROUTER, PHASE_ROUTER_AFTER,
    RouterSelectionHandle,
};
use crate::v41_gpu::{self, V41Shape, V41Source};
use anyhow::{bail, Context, Result};
use ds4_engine::engram::EngramRows;
use ds4_engine::gguf::GgmlType;

/// V4.1 has forty layers; `V41Shape::check` refuses a file that does not.
pub const N_LAYER: u32 = 40;
/// How many decode sessions may hold independent device state at once.
///
/// This is the "four slots" of the service protocol: the device K/V rings and
/// the index-cache mirror are sized per slot so that four sessions do not
/// overwrite one another. It is a capacity, not a promise that the scheduler
/// runs four at once; the scheduler's job is to interleave them so their host
/// waits overlap.
pub const MAX_DECODE_SLOTS: usize = 4;
/// `ds41_hc_split`'s Sinkhorn iteration count.
pub const SINKHORN_ITERS: u32 = 20;
/// The epsilon inside the HC split, which is not the model's RMS epsilon.
pub const HC_EPS: f32 = 1e-6;
/// `ds4_expert_weight_scale`.
pub const EXPERT_WEIGHT_SCALE: f32 = 1.5;
/// `ds4_swiglu_limit` for the routed and shared experts.
pub const SWIGLU_CLAMP_EXP: f32 = 10.0;

/// `ds4_layer_compress_ratio`: 0 for layers 0-1, 2 for 2-19, 1 for 20+.
pub fn compress_ratio(il: u32) -> u32 {
    if il < 2 {
        0
    } else if il < 20 {
        2
    } else {
        1
    }
}

/// The four layers that publish a compressed KV row.
pub fn kv_source(il: u32) -> bool {
    matches!(il, 2 | 8 | 14 | 20)
}

/// Whether the layer SCORES over the published KV rows, as opposed to publishing one.
///
/// Only these layers run the indexer, and only the indexer wants `split`/`qr` on the
/// host: `ffn_norm` reaches the router on the device. Kept as its own name because it
/// is what the merge's exposure test keys on, and `index_source` is a different fact.
pub fn scores_published_rows(il: u32) -> bool {
    matches!(il, 24 | 28 | 32 | 36)
}

/// The layers that score and pick over the published rows.
pub fn index_source(il: u32) -> bool {
    kv_source(il) || scores_published_rows(il)
}

/// Whether THIS position's walk needs the attention norm, split and qr on the host.
///
/// The merge (`DS4_V41_MERGE`) drops the mix+project's host read on every layer that
/// does not itself need it. Which layers those are depends on the position, not only on
/// the layer: an index-source layer hands `ffn_norm` to the router instead of reading
/// it, and on an even position at a kv source the publish path's router does not run at
/// all. This predicate lives next to that condition so the exposure decision and the walk
/// cannot drift apart; `v41_bridge::attention_output_then_after_attention` asks this same
/// function before it decides whether to commit and read the five vectors back.
pub fn host_settle_on_attention(il: u32, pos: u32) -> bool {
    // A kv source ALWAYS settles, at every position. The compressor reads the attention
    // norm on the host -- `matmul_plain(ckw, ckk, d, head_dim, &norm)` and, on a ratio-2
    // layer, a gate matvec feeding `pool2` -- and that read is unconditional in the
    // compressor's own branch. Keying the settle on position parity here was wrong:
    // parity decides whether the PUBLISH happens, not whether the compressor consumes
    // `norm`, so an odd position at a kv source chained the project and then fed an
    // empty `norm` to the compressor ("compressor: 0 norm floats for an in_dim of 5120").
    kv_source(il) || scores_published_rows(il)
}

/// Whether the output chain will really encode into the buffer the project hands it.
///
/// False exactly when `attention_output_then_after_attention` reaches its
/// host-settled arm, which encodes nothing, commits the project's buffer itself
/// and returns no chain buffer. True whenever `DS4_V41_MERGE` is off for other
/// reasons only if the chain is still chained, so the merge flag is the caller's
/// question, not this one -- see `project_hands_a_buffer`.
fn output_chain_encodes(il: u32, pos: u32) -> bool {
    !host_settle_on_attention(il, pos)
}

/// Whether THIS walk's `hc_mix_norm_then_project` call can be handed a carrier.
///
/// Two conditions, both about an arm inside the callee that the caller cannot see
/// from outside, so the caller asks here instead of finding out afterwards, when the
/// buffer is already gone:
///
/// - the project must take the chained arm (`PHASE_PROJECT` on), because its other
///   arm encodes nothing and the mix+project call refuses a caller-supplied buffer
///   outright rather than dropping it;
/// - the output chain must encode into it afterwards (`output_chain_encodes`),
///   because the host-settled arm commits the buffer itself and returns no handle,
///   and a carrier that never comes back is leaked -- Metal says so loudly
///   ("dropped an open command buffer without calling commit").
///
/// Both are functions of the layer, `pos` and `merge`; the mix weight's type is a
/// function of the layer, so `mix_wants_project` passes it in rather than deciding.
pub fn project_takes_a_buffer(
    il: u32,
    pos: u32,
    merge: bool,
    mix_wants_project: bool,
) -> bool {
    merge && output_chain_encodes(il, pos) && mix_wants_project
}

/// The two layers carrying an engram table.
pub fn engram_layer(il: u32) -> bool {
    il == 1 || il == 14
}

/// A CPU fallback for a routed-expert type with no fused GPU kernel yet.
///
/// The GSQ-RCO Coder export is IQ1_M throughout its routed experts; the fused
/// IQ1_S/IQ2_XXS/Q2_K kernels do not read that block. This path dequantises one
/// expert at a time with the loader's own `dequant_iq1_m` and does the three
/// matvecs on the host, which is slow but lets the rest of the graph be driven on
/// that export. It is a correctness bridge, not a serving path: the next gate is
/// a fused IQ1_M kernel.
fn cpu_routed_moe(
    src: &V41Source<'_>,
    layer: u32,
    selected: &[i32],
    route_weights: &[f32],
    x: &[f32],
    mid_dim: u32,
    out_dim: u32,
    clamp: f32,
) -> Result<crate::v41_bridge::RoutedMoe> {
    use ds4_engine::glm5_stream::dequant_iq1_m;
    use ds4_engine::gguf::GgmlType;
    let d = x.len() as u32;
    if d == 0 || mid_dim == 0 || out_dim == 0 {
        bail!("cpu routed moe: zero dimension");
    }
    let name = |role: &str| format!("blk.{layer}.{role}.weight");
    let gate_sp = src.span(&name("ffn_gate_exps"))?;
    let up_sp = src.span(&name("ffn_up_exps"))?;
    let down_sp = src.span(&name("ffn_down_exps"))?;
    for (what, sp) in [("gate", &gate_sp), ("up", &up_sp), ("down", &down_sp)] {
        if sp.dims.len() != 3 {
            bail!("cpu routed moe: {what} has dims {:?}", sp.dims);
        }
    }
    if gate_sp.dims[0] != d as u64 || gate_sp.dims[1] != mid_dim as u64 {
        bail!("cpu routed moe: gate dims {:?} for in={d} mid={mid_dim}", gate_sp.dims);
    }
    if down_sp.dims[0] != mid_dim as u64 || down_sp.dims[1] != out_dim as u64 {
        bail!("cpu routed moe: down dims {:?} for mid={mid_dim} out={out_dim}", down_sp.dims);
    }
    let gate_row = MoeExpertQuant::row_bytes(gate_sp.ttype, d)? as usize;
    let down_row = MoeExpertQuant::row_bytes(down_sp.ttype, mid_dim)? as usize;
    let gate_bytes = gate_row * mid_dim as usize;
    let down_bytes = down_row * out_dim as usize;
    if gate_sp.ttype != up_sp.ttype {
        bail!(
            "cpu routed moe: gate/up types differ: {:?}/{:?}",
            gate_sp.ttype,
            up_sp.ttype
        );
    }

    let used = selected.len();
    let mut gate = vec![0.0f32; used * mid_dim as usize];
    let mut up = vec![0.0f32; used * mid_dim as usize];
    let mut mid = vec![0.0f32; used * mid_dim as usize];
    let mut out = vec![0.0f32; out_dim as usize];
    let silu = |v: f32| v / (1.0 + (-v).exp());
    for (slot, (&expert, &weight)) in selected.iter().zip(route_weights).enumerate() {
        let e = expert as usize;
        let gate_raw = ds4_engine::glm5_stream::dequant_blocks(
            gate_sp.ttype,
            &gate_sp.bytes[e * gate_bytes..(e + 1) * gate_bytes],
            mid_dim as usize * d as usize,
        )?;
        let up_raw = ds4_engine::glm5_stream::dequant_blocks(
            up_sp.ttype,
            &up_sp.bytes[e * gate_bytes..(e + 1) * gate_bytes],
            mid_dim as usize * d as usize,
        )?;
        let down_raw = ds4_engine::glm5_stream::dequant_blocks(
            down_sp.ttype,
            &down_sp.bytes[e * down_bytes..(e + 1) * down_bytes],
            out_dim as usize * mid_dim as usize,
        )?;
        if gate_raw.len() != mid_dim as usize * d as usize
            || up_raw.len() != mid_dim as usize * d as usize
            || down_raw.len() != out_dim as usize * mid_dim as usize
        {
            bail!("cpu routed moe: expert {e} dequantised to the wrong length");
        }
        let mid_base = slot * mid_dim as usize;
        for j in 0..mid_dim as usize {
            let g = (0..d as usize).map(|i| gate_raw[j * d as usize + i] * x[i]).sum::<f32>();
            let u = (0..d as usize).map(|i| up_raw[j * d as usize + i] * x[i]).sum::<f32>();
            gate[mid_base + j] = g;
            up[mid_base + j] = u;
            mid[mid_base + j] = silu(g.min(clamp)) * u.clamp(-clamp, clamp) * weight;
        }
        for i in 0..out_dim as usize {
            let row = &down_raw[i * mid_dim as usize..(i + 1) * mid_dim as usize];
            out[i] += (0..mid_dim as usize)
                .map(|j| mid[mid_base + j] * row[j])
                .sum::<f32>();
        }
    }
    Ok(crate::v41_bridge::RoutedMoe {
        gate,
        up,
        mid,
        out,
        tail: None,
        shared: None,
    })
}

/// Which plain matvec reads a weight of this type.
///
/// Public because it is the question "can this walk read that export at all",
/// and a gate can ask it of every tensor in a file without a hand-written list
/// of names to drift from. Every arm is a type some real export uses for a
/// tensor `decode_step` reads: F16/F32/Q8_0 from the reference's builds, Q5_K
/// and Q6_K from UD-IQ1_S's attention and shared expert, BF16 from its
/// compressor and indexer projections.
pub fn plain_kind(ty: GgmlType) -> Result<PlainWeight> {
    Ok(match ty {
        GgmlType::F16 => PlainWeight::F16,
        GgmlType::F32 => PlainWeight::F32,
        GgmlType::Q8_0 => PlainWeight::Q8_0,
        GgmlType::Q5_K => PlainWeight::Q5_K,
        GgmlType::Q6_K => PlainWeight::Q6_K,
        GgmlType::BF16 => PlainWeight::BF16,
        other => bail!(
            "{other:?} has no plain matvec. Adding one means a kernel and a gate, not an \
             arm here."
        ),
    })
}

/// Which stage the walk is reporting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    /// The embedding, replicated across the HC lanes. Layer is 0.
    Embed,
    /// The residual after an engram layer's addition.
    EngramResidual,
    /// The attention norm feeding the projections.
    AttnNorm,
    /// `hc_attn_split`: the attention-side HC split.
    AttnSplit,
    /// `attn_qr`: the q low-rank stage after its norm, which the indexer also reads.
    AttnQr,
    /// The indexer's scores over the published rows.
    IndexScores,
    /// `attn_low`: the attention output's low-rank stage, before `attn_output_b`.
    AttnLow,
    /// The attention output for this layer.
    Block,
    /// `after_attn`: the residual with the attention block folded in.
    AfterAttn,
    /// `hc_ffn_split`: the FFN-side HC split.
    FfnSplit,
    /// The FFN norm feeding the router and the experts.
    FfnNorm,
    /// `moe_route_logits`: the router's matvec, before the bias and selection.
    RouteLogits,
    /// `moe_shared`: the shared expert's down projection.
    MoeShared,
    /// `moe_routed`: the routed experts' summed down projection.
    MoeRouted,
    /// `moe_block`: routed plus shared, rounded.
    MoeBlock,
    /// `pre`: the HC weights the NEXT layer's weighted sum reads.
    Pre,
    /// The residual leaving the layer.
    Residual,
    /// The logits. Layer is `N_LAYER`.
    Logits,
}

impl Stage {
    /// The name the reference's stage dump records this under, where it records
    /// one, and the width the value must have given a shape.
    ///
    /// Exposed so the mapping is CHECKABLE. Eleven of these were added after the
    /// walk moved into the library, read off the dump's names, and a name is a
    /// guess until something confirms it -- the dump also records each value's
    /// count, and eleven distinct widths agreeing is confirmation that needs no
    /// model weights to run.
    pub fn dump_name_and_width(self, shape: &V41Shape) -> Option<(&'static str, u32)> {
        let d = shape.d_embd;
        let hc_values = d * shape.n_hc;
        let mix_hc = 2 * shape.n_hc + shape.n_hc * shape.n_hc;
        Some(match self {
            Stage::Embed => ("embed", hc_values),
            Stage::EngramResidual => ("engram_residual", hc_values),
            Stage::AttnNorm => ("attn_norm", d),
            Stage::AttnSplit => ("hc_attn_split", mix_hc),
            Stage::AttnQr => ("attn_qr", shape.n_lora_q),
            Stage::AttnLow => ("attn_low", shape.n_out_group * shape.n_lora_o),
            Stage::Block => ("block", d),
            Stage::AfterAttn => ("after_attn", hc_values),
            Stage::FfnSplit => ("hc_ffn_split", mix_hc),
            Stage::FfnNorm => ("ffn_norm", d),
            Stage::RouteLogits => ("moe_route_logits", shape.n_expert),
            Stage::MoeShared => ("moe_shared", d),
            Stage::MoeRouted => ("moe_routed", d),
            Stage::MoeBlock => ("moe_block", d),
            Stage::Pre => ("pre", shape.n_hc),
            Stage::Residual => ("residual", hc_values),
            // The indexer's score count depends on the position, and the logits
            // are checked against the position table rather than the stage dump.
            Stage::IndexScores | Stage::Logits => return None,
        })
    }

    /// Every stage, for a gate that wants to check them all.
    pub const ALL: &'static [Stage] = &[
        Stage::Embed,
        Stage::EngramResidual,
        Stage::AttnNorm,
        Stage::AttnSplit,
        Stage::AttnQr,
        Stage::IndexScores,
        Stage::AttnLow,
        Stage::Block,
        Stage::AfterAttn,
        Stage::FfnSplit,
        Stage::FfnNorm,
        Stage::RouteLogits,
        Stage::MoeShared,
        Stage::MoeRouted,
        Stage::MoeBlock,
        Stage::Pre,
        Stage::Residual,
        Stage::Logits,
    ];
}

/// What a caller can observe as the walk runs.
///
/// The default implementation sees everything and does nothing, so `&mut ()`
/// drives a plain decode.
pub trait StepTap {
    fn see(&mut self, _pos: u32, _layer: u32, _stage: Stage, _values: &[f32]) -> Result<()> {
        Ok(())
    }
}

impl StepTap for () {}

/// Which of the two paths a type-routed stage took, so a caller can tell.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StepReport {
    /// `attention_output_low_q8` ran, rather than the eight grouped matvecs.
    ///
    /// This is the only stage with genuinely two paths. The shared expert looked
    /// like a second one until `matmul_q8_0_bf16` turned out to be an alias for
    /// the same call `matmul_plain_round` already makes.
    pub fused_attn_output: bool,
    /// Nanoseconds spent reading this position's engram rows.
    ///
    /// Reported because the read is the one part of a step that touches the
    /// disk, and it lands in neither the GPU counter nor any command buffer's
    /// attribution -- it would otherwise be invisible inside `rest`, which is
    /// exactly where a harness that prefetched the rows used to hide it
    /// altogether.
    pub engram_ns: u64,
}

/// The state `ds41_gpu_graph` carries, both across layers and across positions.
#[derive(Clone)]
pub struct V41State {
    /// One 128-row raw KV ring per layer.
    window: Vec<Vec<f32>>,
    /// One compressed cache per owner.
    compressed: Vec<Vec<f32>>,
    /// One indexer-key cache per owner.
    index_cache: Vec<Vec<f32>>,
    /// `pool2`'s first half of a ratio-2 pair, per owner.
    prev_kv: Vec<Vec<f32>>,
    prev_score: Vec<Vec<f32>>,
    /// NOT recomputed on a layer that is not an index source: it carries over.
    /// At position 0 layer 20 writes it and layers 21-39 gather with it, so a
    /// port that cleared it per layer would differ.
    selected_comp: Vec<i32>,
}

impl V41State {
    /// Serialise every field, for a prefill snapshot kept on disk. The format is
    /// private to `V41PrefillSnapshot::save`/`load`: little-endian u64 counts
    /// and lengths, then raw f32/i32 values.
    pub fn write_parts(&self, w: &mut dyn std::io::Write) -> std::io::Result<()> {
        for rows in [&self.window, &self.compressed, &self.index_cache, &self.prev_kv, &self.prev_score] {
            snap_io::put_u64(w, rows.len() as u64)?;
            for r in rows.iter() {
                snap_io::put_f32s(w, r)?;
            }
        }
        snap_io::put_u64(w, self.selected_comp.len() as u64)?;
        for v in &self.selected_comp {
            w.write_all(&v.to_le_bytes())?;
        }
        Ok(())
    }

    /// The inverse of `write_parts`, checked against `shape`'s fixed-size
    /// fields so a snapshot from another export fails here rather than in a
    /// kernel.
    pub fn read_parts(r: &mut dyn std::io::Read, shape: &V41Shape) -> Result<Self> {
        let template = Self::new(shape);
        let mut vv = |r: &mut dyn std::io::Read, want: &Vec<Vec<f32>>, fixed: bool, what: &str| -> Result<Vec<Vec<f32>>> {
            let n = snap_io::get_u64(r)? as usize;
            if n != want.len() {
                bail!("prefill snapshot: {what} has {n} entries, this export wants {}", want.len());
            }
            let mut out = Vec::with_capacity(n);
            for t in want.iter() {
                let v = snap_io::get_f32s(r)?;
                if fixed && v.len() != t.len() {
                    bail!("prefill snapshot: {what} row of {} values, this export wants {}", v.len(), t.len());
                }
                out.push(v);
            }
            Ok(out)
        };
        let window = vv(r, &template.window, true, "window")?;
        let compressed = vv(r, &template.compressed, false, "compressed")?;
        let index_cache = vv(r, &template.index_cache, false, "index_cache")?;
        let prev_kv = vv(r, &template.prev_kv, true, "prev_kv")?;
        let prev_score = vv(r, &template.prev_score, true, "prev_score")?;
        let n = snap_io::get_u64(r)? as usize;
        let mut selected_comp = Vec::with_capacity(n);
        for _ in 0..n {
            let mut b = [0u8; 4];
            r.read_exact(&mut b)?;
            selected_comp.push(i32::from_le_bytes(b));
        }
        Ok(Self { window, compressed, index_cache, prev_kv, prev_score, selected_comp })
    }

    pub fn new(shape: &V41Shape) -> Self {
        let hd = shape.head_dim as usize;
        Self {
            window: (0..N_LAYER).map(|_| vec![0.0f32; 128 * hd]).collect(),
            compressed: (0..4).map(|_| Vec::new()).collect(),
            index_cache: (0..4).map(|_| Vec::new()).collect(),
            prev_kv: (0..4).map(|_| vec![0.0f32; hd]).collect(),
            prev_score: (0..4).map(|_| vec![0.0f32; hd]).collect(),
            selected_comp: Vec::new(),
        }
    }

    /// How many compressed rows an owner holds, for a caller checking growth.
    pub fn compressed_rows(&self, owner: usize, head_dim: u32) -> usize {
        self.compressed[owner].len() / head_dim as usize
    }

    /// How many indexer keys an owner holds.
    pub fn index_rows(&self, owner: usize, idx_dim: u32) -> usize {
        self.index_cache[owner].len() / idx_dim as usize
    }
}

/// Weight bytes, by type, from whichever source the model came from.
struct Weights<'a> {
    src: &'a V41Source<'a>,
}

impl<'a> Weights<'a> {
    /// A tensor's bytes with its type asserted, for the stages that take one.
    fn typed(&self, name: &str, want: GgmlType) -> Result<&'a [u8]> {
        let sp = self.src.span(name)?;
        if sp.ttype != want {
            bail!("{name} is {:?}, and this stage needs {want:?}", sp.ttype);
        }
        Ok(sp.bytes)
    }

    fn f32v(&self, name: &str) -> Result<Vec<f32>> {
        v41_gpu::read_f32_tensor_from(self.src, name)
    }

    /// A tensor and the plain-matvec kind that reads it, from the file's type.
    ///
    /// `metal_graph_matmul_plain_tensor` dispatches on the WEIGHT's type and
    /// V4.1 mixes types inside one layer, so the type is read rather than
    /// assumed per name. Every arm here is a type some real export uses for a
    /// tensor this walk reads.
    fn plain(&self, name: &str) -> Result<(&'a [u8], PlainWeight)> {
        let sp = self.src.span(name)?;
        let kind = plain_kind(sp.ttype)
            .with_context(|| format!("reading {name} as a plain matvec weight"))?;
        Ok((sp.bytes, kind))
    }

    /// The engram norms, under whichever spelling the export uses.
    ///
    /// The reference's export ships `engram_q_norm` and `engram_k_norm`
    /// separately. UD-IQ1_S ships neither: it has `engram_gate`, which is their
    /// PRODUCT -- established bit-exact by `v41_engram_gate_fusion`, not inferred
    /// from the name. So where the file has the gate, that IS the q_norm and the
    /// k_norm is a ones vector: the fusion is already applied, and multiplying by
    /// a second factor would apply it twice.
    fn engram_norms(&self, layer: u32) -> Result<(Vec<f32>, Vec<f32>)> {
        let q = format!("blk.{layer}.engram_q_norm.weight");
        if self.src.contains(&q) {
            let k = format!("blk.{layer}.engram_k_norm.weight");
            return Ok((self.f32v(&q)?, self.f32v(&k)?));
        }
        let gate = format!("blk.{layer}.engram_gate.weight");
        if self.src.contains(&gate) {
            let fused = self.f32v(&gate)?;
            let ones = vec![1.0f32; fused.len()];
            return Ok((fused, ones));
        }
        bail!(
            "layer {layer} has neither engram_q_norm nor the fused engram_gate, so the \
             engram addition has no norms to apply"
        )
    }

    fn ttype(&self, name: &str) -> Result<GgmlType> {
        Ok(self.src.span(name)?.ttype)
    }
}

/// One decode step.
///
/// `engram` supplies this position's rows, `[engram layer][ENGRAM_COLS *
/// ENGRAM_DIM]`, and is asked for them exactly once here. It is a supplier
/// rather than a slice of rows because the n-gram hash reads the tokens BEFORE
/// this one: whatever owns that rolling history has to own the read, and a step
/// that built its own would give every position the first one's rows. An
/// `EngramReader` reads them off the table's own uncached descriptors as this
/// call asks for them -- so the engram cost is inside the step rather than
/// prefetched out of sight of it -- and `PrecomputedRows` supplies them for an
/// export that ships the table without the addressing that reaches a row.
#[allow(clippy::too_many_arguments)]
/// Per-step accounting for a prefill, summed ACROSS steps.
///
/// Placed on BOTH step funnels, with a counter each, because every single-funnel guess
/// has been wrong. First attempt: `V41DecodeSession::step` -- the report printed zero
/// times, because gen.rs has eight `prefill` call sites and ten `emit_profile` sites
/// across several routes and the served one does not reach that wrapper. Second guess:
/// `decode_step` as "the funnel every route shares" -- but it has exactly ONE caller,
/// that same wrapper, so it cannot run either. The served route most likely takes
/// `V41DecodeSession::step_batch` -> `decode_step_batch` (gen.rs calls it directly),
/// batched even at one slot.
///
/// So neither funnel is assumed. Both are counted, and the report NAMES which one
/// fired. A report that cannot say whether it is on the path that ran is how two
/// rounds were spent here: an instrument has to carry the evidence that it fired.
///
/// What is accumulated is what the bridge already measures correctly: `gpu_ns` from
/// Metal's `GPUEndTime - GPUStartTime` -- GPU-busy, not wall clock. `V41DecodeSession::step`
/// calls `bridge.reset_cost()` on entry, so per-token costs never accumulated anywhere
/// and a prefill's GPU/host split had never been read.
pub(crate) static STEP_N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static STEP_WALL_NS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
pub(crate) static STEP_GPU_NS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
pub(crate) static STEP_CBS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static STEP_HOST_CHARGES: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
pub(crate) static BATCH_N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static BATCH_CALLS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
pub(crate) static BATCH_WALL_NS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
pub(crate) static BATCH_GPU_NS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
pub(crate) static BATCH_CBS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static BATCH_HOST_CHARGES: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// REPORTED FROM THE FIRST CALL, not every 128th. The previous threshold was
/// `n % 128 == 0` alone, and that is why a round was lost: the report printed zero
/// times and I read that as "this path never ran", when it equally means "ran fewer
/// than 128 times". A report that only speaks after 128 events cannot tell absence of
/// evidence from evidence of absence -- so it speaks at 1, 8 and 64 as well.
fn due(n: u64) -> bool {
    n == 1 || n == 8 || n == 64 || n % 128 == 0
}

pub fn decode_step<T: StepTap>(
    bridge: &V41Bridge,
    src: &V41Source<'_>,
    shape: &V41Shape,
    state: &mut V41State,
    slot: usize,
    pos: u32,
    token: i32,
    engram: &mut dyn EngramRows,
    pre: &mut Vec<f32>,
    tap: &mut T,
    capture: bool,
) -> Result<(Vec<f32>, StepReport)> {
    let step_t0 = std::time::Instant::now();
    let w = Weights { src };
    // Once per step, before any layer: the history advances inside this call,
    // so asking per engram layer would consume two positions a token.
    let engram_t0 = std::time::Instant::now();
    let engram_rows = engram.rows_for(token)?;
    let engram_ns = engram_t0.elapsed().as_nanos() as u64;
    let eps = v41_gpu::EXPECTED.rms_eps;
    let (d, hc, ff) = (shape.d_embd, shape.n_hc, shape.n_ff_exp);
    let (n_head, head_dim) = (shape.n_head, shape.head_dim);
    let (n_expert, used) = (shape.n_expert, shape.n_expert_used);
    let (idx_heads, idx_dim) = (shape.n_indexer_head, shape.n_indexer_head_dim);
    // `hc_values` and `mix_hc` used to be derived here; `hc_mix_then_norm`
    // derives and checks both itself now, so a second copy could only drift.
    let mut report = StepReport {
        engram_ns,
        ..Default::default()
    };

    let mut residual = v41_gpu::embed_token_hc_from(src, token as u32, shape)?;
    tap.see(pos, 0, Stage::Embed, &residual)?;

    // `ds41_graph_step` reseeds `pre` with {1, 0, 0, 0} before layer 0 of EVERY
    // position: it is not carried from the previous token's last ffn_split.
    pre.clear();
    pre.resize(hc as usize, 0.0);
    pre[0] = 1.0;

    for il in 0..N_LAYER {
        // The attention split is consumed by the output chain, so its host
        // read (and the wait) stays for now; q and kv are device buffers.
        // The split is on the device (`split_dev`), so the output chain does
        // not need the host copy -- but the compressor and indexer still read
        // `norm`/`qr` on the index-source layers, and a capturing caller reads
        // everything. The merge was rejected at 182.16 vs 138.45 in a single
        // back-to-back invocation -- but the merge-on arm ran FIRST in that
        // A/B, so arm order is confounded with the wall clock, and the phase
        // swings 10-25% on the minute scale. The structural half is not in
        // doubt (146 -> 114 cbs, drain 43.1 -> 29.9 ms, text identical), so it
        // is re-tested behind DS4_V41_MERGE=1 and A/B'd in BOTH orders.
        let merge = std::env::var("DS4_V41_MERGE").map(|v| v != "0").unwrap_or(false);
        // Same condition as the batched walk below, and for the same reason: the
        // merge may only drop the project's host read on a layer whose output
        // chain really encodes into the project's buffer, and only the fused
        // output arm does. This walk passes `carry::Buffers::None` either way, so
        // the failure mode here is not a stranded carrier but a starved unfused
        // arm: with `need_host` false the host `attn_split` is deliberately empty
        // and the unfused chain reads it as gates.
        let merge_fuses =
            phase_on(PHASE_ATTN_OUT) && w.plain(&format!("blk.{il}.hc_ffn_fn.weight"))?.1 == PlainWeight::F32;
        let need_host =
            !merge || capture || !merge_fuses || host_settle_on_attention(il, pos);
        let _ = capture;
        // `pre` is tapped as this layer's INPUT, which is where the reference
        // taps it. Ours emitted it at the END of the layer instead, so every
        // value was filed one layer early: our layer 0 `pre` hashed to his
        // LAYER 1 row exactly, and his layer 0 row is the seed [1, 0, 0, 0]
        // that no layer has touched yet. The numbers were never wrong -- the
        // index was -- and `v41_forward` could not run on this machine to say
        // so, because its fixture lives on a volume that is normally unmounted.
        tap.see(pos, il, Stage::Pre, pre)?;
        let b = |n: &str| format!("blk.{il}.{n}");
        let ratio = compress_ratio(il);
        let n_comp = if ratio != 0 { (pos + 1) / ratio } else { 0 };
        let own = v41_gpu::cache_owner(il as usize);

        // ds41_graph_before_attention: the engram, then the HC mix.
        if engram_layer(il) {
            let i = if il == 1 { 0 } else { 1 };
            let rows = engram_rows
                .get(i)
                .with_context(|| format!("no engram rows for layer {il} (index {i})"))?;
            let (wb, kind) = w.plain(&b("engram_kv.weight"))?;
            // `matmul_plain_round` does both in one command buffer, which is
            // what `bf16_round` after a matvec always meant.
            let kv = bridge.matmul_plain_round(wb, kind, rows.len() as u32, 5 * d, rows)?;
            let (q_norm, k_norm) = w.engram_norms(il)?;
            residual = bridge.engram_add(&residual, &kv, &q_norm, &k_norm, d, eps)?;
            tap.see(pos, il, Stage::EngramResidual, &residual)?;
        }
        // ds41_graph_before_attention and ds41_attention_project in ONE command
        // buffer: his own phase is five stages and ours was five buffers. The
        // mix chain ends with the attention norm and the projection begins by
        // reading it, so the norm stays on the device between them; the Q and KV
        // branches then read it without a barrier against each other, and
        // `qr_raw` and `kv_raw` never exist on the host at all.
        //
        // The projections round to BF16 before their norm and `ds41_norm`
        // rounds again after; both rounds ride inside the chain.
        let (hcw, hck) = w.plain(&b("hc_attn_fn.weight"))?;
        let (qaw, qak) = w.plain(&b("attn_q_a.weight"))?;
        let (qbw, qbk) = w.plain(&b("attn_q_b.weight"))?;
        let (kvw, kvk) = w.plain(&b("attn_kv.weight"))?;
        let window_slot = (pos % 128) as usize;
        let window_dev = bridge.ensure_window(slot, il as usize, &state.window[il as usize], head_dim)?;
        let proj = bridge.hc_mix_norm_then_project(
            &residual,
            hcw,
            hck,
            &w.f32v(&b("hc_attn_scale.weight"))?,
            &w.f32v(&b("hc_attn_base.weight"))?,
            pre,
            &w.f32v(&b("attn_norm.weight"))?,
            hc,
            SINKHORN_ITERS,
            HC_EPS,
            qaw,
            qak,
            &w.f32v(&b("attn_q_a_norm.weight"))?,
            qbw,
            qbk,
            kvw,
            kvk,
            &w.f32v(&b("attn_kv_a_norm.weight"))?,
            d,
            shape.n_lora_q,
            n_head,
            head_dim,
            pos,
            ratio != 0,
            eps,
            1,
            Some((&window_dev, window_slot)),
            need_host,
            // The single-token walk opens `"attn_project"` itself: there is no
            // second slot to share a submission with.
            carry::Buffers::None,
        )?;
        let attn_split = proj.split;
        let norm = proj.norm;
        let qr = proj.qr;
        if need_host {
            tap.see(pos, il, Stage::AttnNorm, &norm)?;
            tap.see(pos, il, Stage::AttnSplit, &attn_split)?;
            tap.see(pos, il, Stage::AttnQr, &qr)?;
        }

        // The mix chain has already blitted the current KV row into the device
        // window at `pos % 128`; the host ring is only the first-use template.

        // ds41_attention_publish, at the four kv sources.
        if kv_source(il) {
            let (ckw, ckk) = w.plain(&b("attn_compressor_kv.weight"))?;
            // The whole publish path in ONE command buffer: six submissions on a
            // ratio-2 layer at an odd position, four on a ratio-1 layer.
            //
            // The check that allowed this: `pool2` is a no-op on an even position and
            // its `pairs == 0` comes from `pos` alone, so the branch is decided at
            // ENCODE time. Everything the host needs -- `pool_kv` and `score` for
            // `state.prev_*`, the published pair for the two growing caches -- is read
            // back at the END, so none of it puts a stop inside the chain. That is
            // what separates this cluster from `attn_project`, whose `state.index_cache`
            // append is READ by the indexer score in the same iteration.
            if phase_on(PHASE_COMPRESSOR) {
                let publishing = (pos + 1) % ratio == 0;
                let gw = if ratio == 2 {
                    Some(w.plain(&b("attn_compressor_gate.weight"))?)
                } else {
                    None
                };
                let cnw = if publishing {
                    Some(w.f32v(&b("attn_compressor_norm.weight"))?)
                } else {
                    None
                };
                let ikp = if publishing {
                    Some(w.plain(&b("indexer.attn_k.weight"))?)
                } else {
                    None
                };
                let knw = if publishing {
                    Some(w.f32v(&b("indexer.k_norm.weight"))?)
                } else {
                    None
                };
                let out = bridge.compressor_publish(
                    ckw,
                    ckk,
                    // Ratio 1 rounds, ratio 2 does not -- his behaviour, not a choice
                    // here.
                    ratio == 1,
                    gw.as_ref().map(|(a, k)| (*a, *k)),
                    &norm,
                    d,
                    head_dim,
                    &state.prev_kv[own],
                    &state.prev_score[own],
                    pos,
                    match (&cnw, &ikp, &knw) {
                        (Some(nw), Some((ikw, ikk)), Some(kn)) => Some(CompressorPublish {
                            norm_weight: nw,
                            ik_weight: ikw,
                            ik_kind: *ikk,
                            ik_norm_weight: kn,
                            idx_dim,
                            rope_pos: pos + 1 - ratio,
                            compressed: ratio != 0,
                            eps,
                        }),
                        _ => None,
                    },
                )?;
                // His `last_even = (start + rows - 1) & ~1` with rows = 1 is
                // `pos & ~1`, so the pair half is copied only on EVEN positions.
                if ratio == 2 && pos % 2 == 0 {
                    state.prev_kv[own] = out.pool_kv.clone();
                    state.prev_score[own] = out
                        .score
                        .clone()
                        .context("the gate matvec was asked for but no score came back")?;
                }
                if let Some((ik, latent)) = out.published {
                    state.index_cache[own].extend_from_slice(&ik);
                    state.compressed[own].extend_from_slice(&latent);
                }
            } else {
                // Ratio 1 rounds, ratio 2 does not -- his behaviour, not a choice
                // here -- so the fused call is used only where the round happens.
                let pool_kv = if ratio == 1 {
                    bridge.matmul_plain_round(ckw, ckk, d, head_dim, &norm)?
                } else {
                    bridge.matmul_plain(ckw, ckk, d, head_dim, &norm)?
                };
                let mut latent = pool_kv.clone();
                if ratio == 2 {
                    let (cgw, cgk) = w.plain(&b("attn_compressor_gate.weight"))?;
                    let score = bridge.matmul_plain(cgw, cgk, d, head_dim, &norm)?;
                    if let Some(pooled) = bridge.pool2(
                        &pool_kv,
                        &score,
                        &state.prev_kv[own],
                        &state.prev_score[own],
                        head_dim,
                        pos,
                    )? {
                        latent = pooled;
                    }
                    // His `last_even = (start + rows - 1) & ~1` with rows = 1 is
                    // `pos & ~1`, and the copy happens only when that is >= start,
                    // i.e. on EVEN positions. An odd position leaves the pair half
                    // from the even one before it in place.
                    if pos % 2 == 0 {
                        state.prev_kv[own] = pool_kv.clone();
                        state.prev_score[own] = score.clone();
                    }
                }
                if (pos + 1) % ratio == 0 {
                    let rope_pos = pos + 1 - ratio;
                    latent = bridge.rms_norm_weight_bf16(
                        &latent,
                        &w.f32v(&b("attn_compressor_norm.weight"))?,
                        eps,
                    )?;
                    let (ikw, ikk) = w.plain(&b("indexer.attn_k.weight"))?;
                    let mut ik = bridge.matmul_then_norm(
                        ikw,
                        ikk,
                        head_dim,
                        idx_dim,
                        &latent,
                        &w.f32v(&b("indexer.k_norm.weight"))?,
                        eps,
                    )?;
                    // Four dispatches in one command buffer. The two cache
                    // appends moved below the call: they are host work on separate
                    // Vecs and neither feeds the other's rope.
                    bridge.rope_pair_then_quantize(
                        &mut ik,
                        idx_dim,
                        1,
                        Some(2),
                        &mut latent,
                        head_dim,
                        1,
                        Some(3),
                        rope_pos,
                        ratio != 0,
                        false,
                    )?;
                    state.index_cache[own].extend_from_slice(&ik);
                    state.compressed[own].extend_from_slice(&latent);
                }
            }
        }

        // ds41_attention_select_published + pick
        if n_comp != 0 && index_source(il) {
            let (iqw, iqk) = w.plain(&b("indexer.attn_q_b.weight"))?;
            let (ipw, ipk) = w.plain(&b("indexer.proj.weight"))?;
            // The indexer's four stages in ONE command buffer. `qr` and `norm` are
            // legitimately on the host -- `attn_project` made them and the KV ring
            // consumes its `kv` there -- so they are uploads, not round trips. The
            // block still ENDS on the host at the topk, which is a real stop.
            //
            // `attn_project` itself cannot join: the compressor path appends to
            // `state.index_cache` and the score reads it, in this same iteration on
            // layers 2, 8, 14 and 20.
            let idx_chained = phase_on(PHASE_INDEXER);
            // Empty in the chained arm, so nothing may be sized from them.
            let (iq, iw) = if idx_chained {
                (Vec::new(), Vec::new())
            } else {
                let mut iq = bridge.matmul_plain_round(
                    iqw,
                    iqk,
                    shape.n_lora_q,
                    idx_heads * idx_dim,
                    &qr,
                )?;
                bridge.rope_then_quantize(
                    &mut iq,
                    idx_dim,
                    idx_heads,
                    pos,
                    ratio != 0,
                    false,
                    2,
                )?;
                let iw = bridge.matmul_plain_round(ipw, ipk, d, idx_heads, &norm)?;
                (iq, iw)
            };
            let key_dev = bridge.sync_key_cache(slot, own, &state.index_cache[own], idx_dim)?;
            let (scores, fused_ids) = if std::env::var("DS4_V41_INDEXER_TOPK_FUSED").as_deref() != Ok("0") {
                bridge.indexer_select_one_dev(
                    &iq,
                    &iw,
                    &state.index_cache[own],
                    &key_dev,
                    n_comp,
                    idx_heads,
                    idx_dim,
                    1.0 / 64.0,
                    if idx_chained {
                        Some(IndexerChain {
                            q_weight: iqw,
                            q_kind: iqk,
                            qr: &qr,
                            qr_dim: shape.n_lora_q,
                            w_weight: ipw,
                            w_kind: ipk,
                            norm: &norm,
                            norm_dim: d,
                            pos,
                            compressed: ratio != 0,
                            quant_format: 2,
                        })
                    } else {
                        None
                    },
                    n_comp.min(512),
                )?
            } else {
                (bridge.indexer_score_one_dev(
                    &iq,
                    &iw,
                    &state.index_cache[own],
                    &key_dev,
                    n_comp,
                    idx_heads,
                    idx_dim,
                    1.0 / 64.0,
                    if idx_chained {
                        Some(IndexerChain {
                            q_weight: iqw,
                            q_kind: iqk,
                            qr: &qr,
                            qr_dim: shape.n_lora_q,
                            w_weight: ipw,
                            w_kind: ipk,
                            norm: &norm,
                            norm_dim: d,
                            pos,
                            compressed: ratio != 0,
                            quant_format: 2,
                        })
                    } else {
                        None
                    },
                )?, None)
            };
            tap.see(pos, il, Stage::IndexScores, &scores)?;
            state.selected_comp = match fused_ids {
                Some(ids) => ids,
                None => bridge.indexer_topk(&scores, n_comp.min(512))?,
            };
        }

        // The gather and the attention in ONE command buffer. The gathered
        // rows are copied straight into the attention's f16 key buffer, so
        // they never needed to be a host Vec; the submission between them
        // existed only because they were one.
        let attended = n_comp.min(512);
        let gather_chained = phase_on(PHASE_GATHER);
        let comp_kv = if n_comp != 0 && !gather_chained {
            bridge.gather_kv(
                &state.compressed[own],
                &state.selected_comp[..attended as usize],
                n_comp,
            )?
        } else {
            Vec::new()
        };
        let n_raw = (pos + 1).min(128);
        let raw_start = (pos + 1 - n_raw) % 128;
        let sinks = w.f32v(&b("attn_sinks.weight"))?;
        // The mix weight decides whether the output chain fuses at all, and the
        // attention can only ride in that chain's buffer when it does, so this
        // lookup moved up from below the attention to above it.
        let (fw, fk) = w.plain(&b("hc_ffn_fn.weight"))?;
        // The attention and the output chain in ONE command buffer. They are the one
        // adjacent pair in this layer with no host work between them: the head rows are
        // produced by the attention and consumed by the low projection, and the host
        // only ever copied them out and handed them back. (The router and the MoE look
        // like such a pair and are not -- the expert slab reads the router's selection
        // on the host, so that boundary is a permanent submission.)
        // Both chains into the output chain need it to be FUSED -- that is the arm
        // that opens the buffer they ride in.
        let out_fused = phase_on(PHASE_ATTN_OUT) && fk == PlainWeight::F32;
        let attn_chained = phase_on(PHASE_ATTN_HEADS) && out_fused;
        let attn_decode = AttentionDecode {
            q: &[],
            q_dev: Some(&proj.q),
            raw_kv: &[],
            raw_kv_dev: Some(&window_dev),
            n_raw,
            raw_cap: 128,
            raw_start,
            comp_kv: &comp_kv,
            sinks: &sinks,
            n_head,
            head_dim,
            round: true,
            gather: if n_comp != 0 && gather_chained {
                Some(GatherKv {
                    source: &state.compressed[own],
                    ids: &state.selected_comp[..attended as usize],
                    source_rows: n_comp,
                })
            } else {
                None
            },
        };
        // In the chained arm the head rows never reach the host, so this is EMPTY and
        // nothing below may size anything from it -- `heads_len` is the extent.
        let mut heads = if attn_chained {
            Vec::new()
        } else {
            bridge.attention_decode_heads_dev(
                attn_decode.q,
                attn_decode.q_dev,
                attn_decode.raw_kv,
                &window_dev,
                attn_decode.n_raw,
                attn_decode.raw_cap,
                attn_decode.raw_start,
                attn_decode.comp_kv,
                attn_decode.sinks,
                attn_decode.n_head,
                attn_decode.head_dim,
                attn_decode.round,
                attn_decode.gather,
            )?
        };
        // `n_head * head_dim` is the attention's own output extent, which is what
        // `heads.len()` was standing in for. Deriving it from the Vec read 0 in the
        // chained arm and the grouped low projection then asked for a group of zero.
        let heads_len = (n_head * head_dim) as usize;
        // ds41_attention_output, strictly linear: the inverse rope, the
        // low-rank projection and the output projection in ONE command buffer.
        // `heads` is 32768 floats whose only consumer is the low projection, so
        // it also stops making a round trip to be handed straight back.
        //
        // The fused low-rank kernel is Q8_0-only, so a K-quant export takes the
        // grouped arm. Both compute `heads -> low -> block`; the fused one just
        // does the first in one dispatch.
        let oa = b("attn_output_a.weight");
        let ob = b("attn_output_b.weight");
        let ty = w.ttype(&oa)?;
        let groups = shape.n_out_group as usize;
        let rank = shape.n_lora_o as usize;
        let low_arm = if ty == GgmlType::Q8_0 {
            report.fused_attn_output = true;
            AttnOutLow::FusedQ8 {
                weight: w.typed(&oa, GgmlType::Q8_0)?,
                group_dim: 4096,
                rank: shape.n_lora_o,
                n_groups: shape.n_out_group,
            }
        } else {
            // His fused kernel is a BLOCK-DIAGONAL projection, not a dense one.
            // It takes `group_dim = 4096`, `rank = n_lora_o`, `n_groups =
            // n_out_group` and asserts `heads.len() == n_groups * group_dim` --
            // 8 x 4096 = 32768 head floats, each group mapping its OWN
            // 4096-slice to 1024 outputs. A dense 4096 -> 8192 matvec is a
            // different linear map and would also have been handed 32768 inputs
            // for an in_dim of 4096, so the first version of this fallback
            // failed loudly rather than quietly. It is eight matvecs over a
            // group-major weight, which is the layout the fused kernel's own
            // byte arithmetic implies (`n_groups * rank * row_bytes`).
            let (aw, _) = w.plain(&oa)?;
            if heads_len % groups != 0 {
                bail!("{heads_len} head floats do not split into {groups} groups");
            }
            let group_dim = heads_len / groups;
            let bs = ty.block_size();
            if bs == 0 || group_dim % bs != 0 {
                bail!("a group of {group_dim} weights is not whole {ty:?} blocks of {bs}");
            }
            let row_bytes = group_dim / bs * ty.type_size();
            let stride = rank * row_bytes;
            if aw.len() < groups * stride {
                bail!(
                    "attn_output_a is {} B, and {groups} groups x {rank} rows x {row_bytes} B \
                     needs {}",
                    aw.len(),
                    groups * stride
                );
            }
            AttnOutLow::Grouped {
                weight: aw,
                ty,
                groups: groups as u32,
                group_dim: group_dim as u32,
                rank: rank as u32,
            }
        };
        let (bw, bk) = w.plain(&ob)?;
        // The router's own inputs, needed before the output chain rather than after
        // it, because the output chain is what encodes the router now.
        // The Coder export stores the router BF16 where the reference stores
        // F32; both are plain matvec weights and the bridge widens BF16 on the
        // host, so the type comes from the file rather than a hardcoded arm.
        let (gate_inp, gate_kind) = w.plain(&b("ffn_gate_inp.weight"))?;
        let exp_bias = w.f32v(&b("exp_probs_b.bias"))?;
        let route_chained = phase_on(PHASE_ROUTER);
        // The router in the OUTPUT CHAIN's buffer. `ffn_norm` is the mix+norm's own
        // output and the logits matvec is its only consumer before the router, so
        // nothing crosses the host between them. It needs the logits matvec to be in
        // the router's buffer too, which is what PHASE_ROUTER does.
        let router_after_chained = phase_on(PHASE_ROUTER_AFTER) && route_chained && out_fused;
        // ds41_attention_output and ds41_graph_after_attention in ONE command
        // buffer. The output projection's block feeds the HC expand and the
        // expand feeds the mix, with nothing on the host reading either
        // intermediate, so the whole run from the roped heads to `ffn_norm` is
        // one submission.
        //
        // ATTN_SPLIT is the sum's gates, not ffn_split: the FFN-side HC sum
        // reads the attention split, which is upstream's behaviour and not a
        // typo.
        // The caller-held command buffer, moved out of `proj` so the layer can hand
        // it to the MoE and commit ONCE for the whole run. It is `Some` exactly when
        // the project had no host readback; the bridge returns it unsubmitted and the
        // layer below is the only place that can submit it, because only the layer
        // knows what still has to be encoded behind it.
        let mut proj_cb = proj.cb;
        let (mut low, mut block, mut after_attn, mut ffn_split, mut ffn_norm, sel_chained, attn_after, chain_cb) =
            bridge
            .attention_output_then_after_attention(
                &mut heads,
                head_dim,
                n_head,
                pos,
                il,
                ratio != 0,
                low_arm,
                bw,
                bk,
                shape.n_out_group * shape.n_lora_o,
                d,
                &residual,
                &attn_split,
                fw,
                fk,
                &w.f32v(&b("hc_ffn_scale.weight"))?,
                &w.f32v(&b("hc_ffn_base.weight"))?,
                &w.f32v(&b("ffn_norm.weight"))?,
                d,
                hc,
                SINKHORN_ITERS,
                HC_EPS,
                eps,
                if attn_chained {
                    Some(attn_decode)
                } else {
                    None
                },
                if router_after_chained {
                    Some(RouterAfter {
                        gate_inp,
                        kind: gate_kind,
                        n_expert,
                        bias: &exp_bias,
                        n_expert_used: used,
                        expert_weight_scale: EXPERT_WEIGHT_SCALE,
                    })
                } else {
                    None
                },
                Some(&proj.split_dev),
                // The project does not commit when it has no host readback, so
                // the attention and output chain ride in its buffer and the
                // layer pays one submission instead of two. Zero on the four
                // index-source layers, where the compressor/indexer read norm/qr.
                proj_cb.take(),
            )?;
        tap.see(pos, il, Stage::AttnLow, &low)?;
        tap.see(pos, il, Stage::Block, &block)?;
        tap.see(pos, il, Stage::AfterAttn, &after_attn)?;
        tap.see(pos, il, Stage::FfnSplit, &ffn_split)?;
        tap.see(pos, il, Stage::FfnNorm, &ffn_norm)?;

        // ds41_moe. The logits matvec rides in the router's own command buffer:
        // `ffn_gate_inp` is the only consumer of `ffn_norm` here and the router
        // is the only consumer of the logits, so the submission between them
        // bought nothing. When the router itself rode in the OUTPUT chain's buffer,
        // the selection is already in hand and nothing is submitted here at all.
        // CRSI round 9 step 2 (opt-in, DS4_V41_DEVICE_ROUTE=1): the router and the
        // routed MoE share ONE submission below (`router_then_routed_moe`), the MoE
        // reading the selection from the router's device buffers. Only on the
        // no-copy expert arm, which is the one that needs no host ids.
        let device_route = std::env::var("DS4_V41_DEVICE_ROUTE").as_deref() == Ok("1")
            && !route_chained
            && sel_chained.is_none()
            && std::env::var("DS4_V41_EXPERT_CACHE").as_deref() == Ok("0")
            && std::env::var("DS4_V41_MOE_SLAB").as_deref() == Ok("0");
        let logits_sep = if route_chained || device_route {
            Vec::new()
        } else {
            bridge.matmul_plain(gate_inp, gate_kind, d, n_expert, &ffn_norm)?
        };
        // Either a handle the chained path will resolve after its own commit, or rows
        // that are already on the host. Both land in `RouterSelection` at the same
        // place, below the commit, so every reader of `sel` sees resolved rows.
        let sel_was_chained = sel_chained.is_some();
        let sel_handle = match sel_chained {
            Some(s) => s,
            // Selected later, in the MoE's own submission; the host never needs it
            // before then on this arm (only diagnostics read `sel` below).
            None if device_route => RouterSelectionHandle::Ready(crate::v41_bridge::RouterSelection {
                probs: Vec::new(),
                selected: Vec::new(),
                weights: Vec::new(),
                logits: None,
            }),
            None => {
                // The single-token walk keeps its own buffer per stage: there is
                // no second slot to share one with, so it opens `"router"` and
                // commits and waits it here. The buffer therefore comes back
                // `None`, and there is nothing to hand the layer's one commit.
                // The handle is `Ready` on this arm, so the rows are already in
                // hand before the next reader of `sel` runs.
                let (sel, back) = bridge.router_select(
                    &logits_sep,
                    &exp_bias,
                    used,
                    EXPERT_WEIGHT_SCALE,
                    if route_chained {
                        Some(RouterLogits {
                            weight: gate_inp,
                            kind: gate_kind,
                            in_dim: d,
                            n_expert,
                            x: &ffn_norm,
                            x_dev: None,
                        })
                    } else {
                        None
                    },
                    carry::Buffers::None,
                )?;
                debug_assert!(back.is_none(), "a router that opened its own buffer committed it");
                sel
            }
        };
        // Two shapes reach this point and both must end with the five vectors in hand.
        //
        // When the bridge kept the chain open (`proj_cb` is `Some`), nothing has been
        // submitted: this layer owns the commit, and the five vectors are only readable
        // after it. When the bridge had to settle on the host -- it does that whenever
        // `host_settle_on_attention` says a later stage needs `ffn_norm` on the host --
        // it committed and waited itself, returned the five vectors EMPTY, and handed the
        // same read handle back instead. Reading the handle covers both shapes; reading it
        // only in the first is what fed an empty `ffn_norm` to the shared expert
        // ("shared expert: 0 inputs for n_embd 5120").
        // The buffer to commit is the one that CARRIES the chain, and that is the
        // bridge's return value, not the caller's original handle: `cb_in` is owned, so
        // the bridge moved it in and can only give it back -- `proj_cb` is `None` on both
        // arms once the call returns. Committing `proj_cb` here and trusting that the
        // bridge had kept it alive is what let the router's writes go unsubmitted, so the
        // selection read back as zeros on one layer and garbage on the next while the
        // layer beside it, which settled on the host, was right. `chain_cb` is `Some` on
        // exactly the arm that encoded into it and left it open.
        if let Some(cb) = chain_cb.or_else(|| proj_cb.take()) {
            cb.commit();
            bridge.wait_and_charge_gpu(&cb);
            if cb.status() == metal::MTLCommandBufferStatus::Error {
                bail!("the chained project + attention + router buffer failed");
            }
        }
        // Now, and only now, the host may read what the chain wrote. The five vectors come
        // out of the handle the bridge kept for this caller: it is the only reader that
        // knows all five lengths, and copying them here rather than inside the bridge is
        // what lets the commit and the read sit next to each other.
        if let Some(attn_after) = attn_after.as_ref() {
            // THE READ POINT for the third reader: drain before copying.
            bridge.wait_deferred();
            let t0 = std::time::Instant::now();
            let ((lo, bl, aa, fs, fnm), rb) = attn_after.read_counted();
            bridge.charge_readback(rb, t0.elapsed().as_nanos() as u64);
            low = lo;
            block = bl;
            after_attn = aa;
            ffn_split = fs;
            ffn_norm = fnm;
            if std::env::var("DS4_V41_SEL_DEBUG").is_ok() {
                eprintln!(
                    "ds4-attndebug: pos={pos} layer={il} low={} block={} after={} split={} norm={}",
                    low.len(), block.len(), after_attn.len(), ffn_split.len(), ffn_norm.len()
                );
            }
        }
        // The router rode in the buffer just committed, so its rows are readable now.
        // This is where the chained arm gets the ids the MoE's encode needs: the expert
        // slab copies exactly these experts, so the selection must be host-readable
        // BEFORE the MoE is encoded.
        let sel = sel_handle.resolve_counted(bridge);
        if std::env::var("DS4_V41_SEL_DEBUG").is_ok() {
            eprintln!(
                "ds4-seldebug: pos={pos} layer={il} chained={} selected={:?} weights={:?} route_chained={route_chained}",
                sel_was_chained,
                sel.selected,
                sel.weights,
            );
        }
        let logits = sel.logits.clone().unwrap_or(logits_sep);
        tap.see(pos, il, Stage::RouteLogits, &logits)?;

        // Measurement-only: the ROUTED EXPERT IDS, which no `Stage` carries
        // (`RouteLogits` is the matvec before selection, and `see` takes f32).
        //
        // These price the only remaining lever on the expert stream. The stream
        // reads 2.39 GB a token and the device is saturated at queue depth 3,
        // so no scheduling change can beat the ~310 ms that costs; the only way
        // down is to read FEWER BYTES, and what a resident cache of a bounded
        // size would save is decided entirely by how much this distribution
        // repeats. Appending ids is the cheapest honest way to find out, and it
        // is off unless the variable names a file.
        if let Ok(path) = std::env::var("DS4_V41_DUMP_ROUTE") {
            use std::io::Write;
            if let Ok(mut f) = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&path)
            {
                let ids: Vec<String> = sel.selected.iter().map(|e| e.to_string()).collect();
                let _ = writeln!(f, "{pos},{il},{}", ids.join(","));
            }
        }

        // The shared expert. The old walk called `matmul_q8_0_bf16` here and this
        // first had a Q8_0 branch beside a plain one to match it -- then reading
        // that method showed it is a one-line alias for `matmul_q8_0_round`,
        // which is exactly what `matmul_plain_round` dispatches to for a Q8_0
        // weight. There were never two paths, so there is one.
        //
        // In the chained arm it is not called here at all: it reads the same
        // `ffn_norm` the routed experts do, so it is encoded into the MoE's own
        // command buffer and its output feeds the add on the device.
        let (gw, gk) = w.plain(&b("ffn_gate_shexp.weight"))?;
        let (uw, uk) = w.plain(&b("ffn_up_shexp.weight"))?;
        let (dw, dk) = w.plain(&b("ffn_down_shexp.weight"))?;
        // The CPU IQ1_M fallback has no device-side tail: it returns host
        // vectors, so the shared expert must be computed separately and the
        // chain cannot be used.
        let (cpu_gate_ty, _, cpu_down_ty) = src.expert_types(il as usize)?;
        let cpu_moe = !matches!(
            cpu_gate_ty,
            GgmlType::IQ1_S | GgmlType::IQ1_M | GgmlType::IQ2_XXS | GgmlType::IQ2_XS
        )
            || !matches!(
                cpu_down_ty,
                GgmlType::IQ1_S | GgmlType::IQ1_M | GgmlType::IQ2_XXS | GgmlType::IQ2_XS | GgmlType::Q2_K
            );
        // The MoE's device-side tail: the shared expert, the residual add and the
        // round+expand, all encoded into the MoE's own command buffer.
        //
        // The tail is legal exactly when `after_attn` and `ffn_split` are readable
        // on the host at the moment the MoE is encoded, because the tail consumes
        // them as host slices. That is a property of how the ATTENTION published
        // its outputs, and it is independent of whether the routed MoE shares a
        // submission with the attention -- which it never can, since its encode
        // needs the selected ids on the host and a selection written by a
        // not-yet-complete buffer is not readable.
        //
        // This comment used to claim the tail inputs "are never ready when it is
        // encoded". That is true only of the chained arm, where the attention's
        // outputs live in a buffer the attention has not committed. In the
        // non-chained arm the attention commits and waits, the read at `attn_after`
        // fills all five vectors, and the tail's inputs are ordinary host slices.
        // The two were conflated here, which forced the tail off even on the arm
        // where it is correct.
        //
        // So the tail is gated on `tail_ok`: the attention settled on the host, so
        // its outputs are real. It defaults ON, because it is the one arm that both
        // instruments agree about -- 386 -> 306 submissions per token and 237.29 ->
        // 213.98 ms/step, with six runs across both arms producing the same 596
        // characters. That is the bar the chain arm failed, and it is the reverse:
        // the chain cut the count and lost the clock, so it is off by default.
        let tail_ok = attn_after.is_none() && !after_attn.is_empty() && !ffn_split.is_empty();
        let chained = tail_ok && phase_on(PHASE_MOE_TAIL);
        let shared_sep = if chained {
            Vec::new()
        } else {
            bridge.shared_expert(gw, gk, uw, uk, dw, dk, &ffn_norm, d, ff, SWIGLU_CLAMP_EXP)?
        };

        // The routed experts, per-layer by type, each tensor carrying its own
        // mapping because layer 32's three do not share one.
        let (gate_ty, up_ty, down_ty) = src.expert_types(il as usize)?;
        if gate_ty != up_ty {
            bail!("layer {il}: gate is {gate_ty:?} but up is {up_ty:?}; no paired arm takes that");
        }
        let quant = MoeExpertQuant {
            gate_up: gate_ty,
            down: down_ty,
        };
        let espan = |role: &str| -> Result<ExpertSpan<'_>> {
            let name = b(role);
            let sp = src.span(&name)?;
            Ok(ExpertSpan {
                bytes: sp.bytes,
                offset: 0,
            })
        };
        // DS4_V41_PIN_ROUTE=1 forces every token and every layer through the
        // SAME six experts. A PROBE, not a mode: it computes the wrong answer
        // on purpose, and exists to hold one variable.
        //
        // `rest` in the five-way split swings 77-186 ms within a single run
        // while GPU, encode, drain and both allocation counters stay flat to a
        // few percent. The candidate is the expert slab's memcpy faulting mmap
        // pages for whichever experts the token happened to route to. Pinning
        // the route keeps the BYTE COUNT identical -- still six experts, three
        // tensors, forty layers -- and changes only WHICH pages are touched, so
        // after the first token everything the slab reads is resident.
        //
        // If the swing collapses, the swing is route-driven page faulting. If
        // it does not move, the slab memcpy is not the cause and the next place
        // to look is the readbacks, which are the other half of `rest`.
        let route: Vec<i32> = if std::env::var("DS4_V41_PIN_ROUTE").as_deref() == Ok("1") {
            (0..sel.selected.len() as i32).collect()
        } else {
            sel.selected.clone()
        };
        // THE ONE PLACE A COMMAND BUFFER CHANGES HANDS, and the only wait that is
        // allowed to cover more than the stage that opened it.
        //
        // `attention_output_then_after_attention` returns an UNSUBMITTED buffer when
        // nothing on the host needs its five vectors, because the whole run from the
        // roped heads to `ffn_norm` has no host consumer. The router is the next thing
        // that wants `ffn_norm`, and in the chained arm it rides in that same buffer
        // rather than being submitted separately. The commit below ends that chain and
        // covers the project, the attention, the after-attention and the router.
        //
        // It cannot cover the routed MoE too. The MoE's ENCODE needs the selected ids
        // on the host -- the expert slab copies exactly those experts into the cache
        // before the kernels are dispatched -- so the selection has to be readable
        // before the MoE is encoded, and a selection written by this buffer is not
        // readable until this buffer completes. One submission per token is therefore
        // the floor here: this one, then the MoE's own.
        //
        // Only the ENCODES are shared. The wait still sits immediately after the work
        // it waits for and nothing crosses the host before it: every value the layers
        // below read -- `low`, `block`, `after_attn`, `ffn_split`, `ffn_norm` -- is
        // read out of these buffers AFTER this commit and its wait, and the MoE's own
        // outputs are read after the MoE's. Composing encodes shortens the submission
        // queue; it never lets a host read run ahead of the GPU work that produces it.
        //
        let routed: RoutedMoe = if device_route {
            if cpu_moe {
                bail!("layer {il}: DS4_V41_DEVICE_ROUTE has no CPU routed-MoE arm");
            }
            let (_sel_dev, moe) = bridge.router_then_routed_moe(
                &ffn_norm,
                gate_inp,
                gate_kind,
                n_expert,
                &exp_bias,
                used,
                EXPERT_WEIGHT_SCALE,
                quant,
                espan("ffn_gate_exps.weight")?,
                espan("ffn_up_exps.weight")?,
                espan("ffn_down_exps.weight")?,
                il,
                ff,
                d,
                SWIGLU_CLAMP_EXP,
                if chained {
                    Some(MoeTail {
                        shexp: SharedExpertWeights {
                            gate: gw,
                            gate_kind: gk,
                            up: uw,
                            up_kind: uk,
                            down: dw,
                            down_kind: dk,
                        },
                        after_attn: &after_attn,
                        ffn_split: &ffn_split,
                        n_hc: hc,
                        n_ff: ff,
                        shexp_clamp: SWIGLU_CLAMP_EXP,
                    })
                } else {
                    None
                },
            )?;
            moe
        } else if cpu_moe {
            eprintln!(
                "ds4-server: V4.1 layer {il}: CPU routed-MoE fallback for IQ1_M \
                 (slow correctness bridge, not a serving path)"
            );
            cpu_routed_moe(src, il, &route, &sel.weights, &ffn_norm, ff, d, SWIGLU_CLAMP_EXP)?
        } else {
            bridge.routed_moe_ids(
            quant,
            espan("ffn_gate_exps.weight")?,
            espan("ffn_up_exps.weight")?,
            espan("ffn_down_exps.weight")?,
            &route,
            il,
            &ffn_norm,
            &sel.weights,
            ff,
            d,
            n_expert,
            SWIGLU_CLAMP_EXP,
            if chained {
                Some(MoeTail {
                    shexp: SharedExpertWeights {
                        gate: gw,
                        gate_kind: gk,
                        up: uw,
                        up_kind: uk,
                        down: dw,
                        down_kind: dk,
                    },
                    after_attn: &after_attn,
                    ffn_split: &ffn_split,
                    n_hc: hc,
                    n_ff: ff,
                    shexp_clamp: SWIGLU_CLAMP_EXP,
                })
            } else {
                None
            },
        )?
        };
        let shared = routed.shared.clone().unwrap_or(shared_sep);
        tap.see(pos, il, Stage::MoeShared, &shared)?;
        tap.see(pos, il, Stage::MoeRouted, &routed.out)?;
        // ds41_moe and ds41_graph_after_moe share the MoE's command buffer: the
        // add of the shared expert, the BF16 round and the HC fold all ride in
        // it, so the block never reaches the host between them. The add used to
        // be a host loop over 5120 floats purely because both summands had just
        // been read back.
        let (moe_block, next_residual) = match routed.tail.clone() {
            Some(t) => t,
            None => {
                let block: Vec<f32> = routed.out.iter().zip(&shared).map(|(a, b)| a + b).collect();
                bridge.round_then_expand(&block, &after_attn, &ffn_split, d, hc)?
            }
        };
        tap.see(pos, il, Stage::MoeBlock, &moe_block)?;
        residual = next_residual;
        *pre = ffn_split[..hc as usize].to_vec();
        tap.see(pos, il, Stage::Residual, &residual)?;
    }

    // ds41_graph_logits
    let normed = bridge.hc_sum_then_norm(
        &residual,
        pre,
        &w.f32v("output_norm.weight")?,
        d,
        hc,
        eps,
        false,
    )?;
    // `ds41_output_projection` passes round = false: no BF16 on the head.
    let (hw, hk) = w.plain("output.weight")?;
    let out = bridge.matmul_plain(hw, hk, d, shape.n_vocab, &normed)?;
    if out.len() as u32 != shape.n_vocab {
        bail!(
            "the head produced {} logits, not {}",
            out.len(),
            shape.n_vocab
        );
    }
    tap.see(pos, N_LAYER, Stage::Logits, &out)?;
    print_cost(bridge);
    {
        use std::sync::atomic::Ordering::Relaxed;
        let c = bridge.cost();
        let n = STEP_N.fetch_add(1, Relaxed) + 1;
        STEP_WALL_NS.fetch_add(step_t0.elapsed().as_nanos() as u64, Relaxed);
        STEP_GPU_NS.fetch_add(c.gpu_ns, Relaxed);
        STEP_CBS.fetch_add(c.command_buffers as u64, Relaxed);
        STEP_HOST_CHARGES.fetch_add(c.host_charges as u64, Relaxed);
        if due(n) {
            let wall = STEP_WALL_NS.load(Relaxed).max(1);
            let gpu = STEP_GPU_NS.load(Relaxed);
            eprintln!(
                "ds4_metal: steps {n} via decode_step | {:.1} ms/step wall, {:.1} ms/step \
                 GPU-busy ({:.1}% of step wall) | {:.1} cbs/step, {:.1} host charges/step",
                wall as f64 / 1e6 / n as f64,
                gpu as f64 / 1e6 / n as f64,
                100.0 * gpu as f64 / wall as f64,
                STEP_CBS.load(Relaxed) as f64 / n as f64,
                STEP_HOST_CHARGES.load(Relaxed) as f64 / n as f64,
            );
        }
    }
    Ok((out, report))
}

/// Decode one token per slot, all at the SAME position.
///
/// One layer loop walks all `n_tokens` slots, and the per-slot arguments are
/// slices indexed by slot: `states[i]`, `slot_of[i]`, `tokens[i]`, `engrams[i]`
/// and `pres[i]` all belong to slot `i`. `pos` is shared: every token in the call
/// is decoded as if it sat at the same position, which is the premise that lets
/// the per-layer control flow be shared. The device rings are per slot and each
/// token writes row `pos % 128` of its OWN mirror, so same-position tokens do not
/// collide in the KV ring. Slots must be DISTINCT: `reset_session_mirrors` is
/// not a cold start -- the next `ensure_window` re-uploads the host ring as a
/// first-use template that is never rewound -- so two tokens sharing a slot
/// would silently share a KV history.
///
/// What is shared and what is not: everything the single-token walk derives from
/// `pos` and `il` alone (`need_host`, `compress_ratio`, whether a phase is
/// chained, the quant arm `low_arm` is folded into) is decided ONCE per layer
/// and used by every slot, because all slots are at the same position and read
/// the same tensors. Everything derived from a token's own activations
/// (`tail_ok`, whether a selection was chained, the shared-expert input) is
/// computed per slot; when two slots DISAGREE about a flag that changes what is
/// computed, this bails rather than silently letting one token's shape decide
/// another's arithmetic.
///
/// The command buffers are the point of the entry point. PHASE A -- the project
/// chain, the attention output chain and the router -- shares ONE buffer across
/// all slots and commits it once at the layer boundary. The carrier is chosen
/// lazily: the first slot that actually produces a buffer owns it, and every
/// later slot is handed it as a passenger. A layer where no slot produces one
/// opens nothing at all, so the arm cannot assume slot 0 has a buffer: the
/// settled (`heads_from`/`router_after`) path returns the caller's handle
/// unchanged and encodes into no buffer of its own.
///
/// The single-token walk always passes `None` and so still opens per stage --
/// only the batched entry has a second slot to share with. Phase B (the MoE
/// tail) keeps one buffer per slot, because expert ids are host-side and the
/// tail cannot be encoded until the router's rows are readable. The tail
/// (`hc_expand_split` + the residual fold) is applied per slot with that slot's
/// own `after_attn`/`ffn_split` because the bridge's fused tail kernel has no
/// token axis. So this is at most 2 submissions per layer (phase A, then the N
/// tails), not N + N.
///
/// Returns one logits vector and one [`StepReport`] per token, in slot order.
/// `StepReport::engram_ns` is that slot's own engram read, since `rows_for`
/// advances rolling history and must be called exactly once per position per
/// slot -- the reads happen before the layer loop, in slot order, not inside it.
///
/// Refuses rather than truncating when the slices disagree in length: silently
/// decoding the first token of a longer list would leave the other slots'
/// positions unadvanced, which is a silent-wrong-answer failure.
pub fn decode_step_batch<T: StepTap>(
    bridge: &V41Bridge,
    src: &V41Source<'_>,
    shape: &V41Shape,
    states: &mut [&mut V41State],
    slot_of: &[usize],
    tokens: &[i32],
    pos: u32,
    engrams: &mut [&mut dyn EngramRows],
    pres: &mut [&mut Vec<f32>],
    tap: &mut T,
    capture: bool,
) -> Result<(Vec<Vec<f32>>, Vec<StepReport>)> {
    let batch_t0 = std::time::Instant::now();
    let n_tokens = tokens.len();
    if n_tokens == 0 {
        bail!("decode_step_batch: zero tokens");
    }
    if states.len() != n_tokens || slot_of.len() != n_tokens || engrams.len() != n_tokens || pres.len() != n_tokens {
        bail!(
            "decode_step_batch: {} tokens but states={} slot_of={} engrams={} pres={}",
            n_tokens,
            states.len(),
            slot_of.len(),
            engrams.len(),
            pres.len()
        );
    }
    for i in 0..n_tokens {
        for j in (i + 1)..n_tokens {
            if slot_of[i] == slot_of[j] {
                bail!(
                    "decode_step_batch: slots {i} and {j} are both slot {}; each token needs \
                     its own device mirror, because a shared slot shares the KV ring",
                    slot_of[i]
                );
            }
        }
    }

    let w = Weights { src };
    let eps = v41_gpu::EXPECTED.rms_eps;
    let (d, hc, ff) = (shape.d_embd, shape.n_hc, shape.n_ff_exp);
    let (n_head, head_dim) = (shape.n_head, shape.head_dim);
    let (n_expert, used) = (shape.n_expert, shape.n_expert_used);
    let (idx_heads, idx_dim) = (shape.n_indexer_head, shape.n_indexer_head_dim);

    // The engram rows for all N slots, read up front and in slot order, because
    // `rows_for` advances that slot's rolling history and must be called exactly
    // once per position. Calling it inside the layer loop would consume two
    // positions on the engram layers, and the single-token walk reads it once
    // per STEP, before any layer -- so this is the same order, N times.
    let mut reports: Vec<StepReport> = Vec::with_capacity(n_tokens);
    let mut engram_rows_per_slot: Vec<&[Vec<f32>]> = Vec::with_capacity(n_tokens);
    // `split_first_mut` hands out one disjoint `&mut dyn EngramRows` at a time,
    // so the borrow each `rows_for` returns does not conflict with the next
    // slot's call.
    let mut rest: &mut [&mut dyn EngramRows] = engrams;
    for i in 0..n_tokens {
        let (head, tail) = rest.split_first_mut().expect("engram slots are disjoint");
        rest = tail;
        let t0 = std::time::Instant::now();
        let rows = head.rows_for(tokens[i])?;
        reports.push(StepReport {
            engram_ns: t0.elapsed().as_nanos() as u64,
            ..Default::default()
        });
        engram_rows_per_slot.push(rows);
    }

    // Per-slot `residual`, the host vector the layer loop carries. `pre` lives in
    // `pres[i]` so the caller keeps it, exactly as the single-token walk does.
    let mut residuals: Vec<Vec<f32>> = Vec::with_capacity(n_tokens);
    for i in 0..n_tokens {
        let residual = v41_gpu::embed_token_hc_from(src, tokens[i] as u32, shape)?;
        tap.see(pos, 0, Stage::Embed, &residual)?;
        residuals.push(residual);
        // `ds41_graph_step` reseeds `pre` with {1, 0, 0, 0} before layer 0 of
        // EVERY position: it is not carried from the previous token's last
        // ffn_split.
        let pre = &mut *pres[i];
        pre.clear();
        pre.resize(hc as usize, 0.0);
        pre[0] = 1.0;
    }

    // DS4_V41_BATCH_CHAIN: how many layers took each chained phase this step,
    // printed with the DS4_V41_COST lines so an arm that never switched shows.
    let (mut chained_a_layers, mut chained_b_layers) = (0u32, 0u32);
    for il in 0..N_LAYER {
        // Everything below that depends only on `il` and `pos` is decided once
        // for the layer: all N slots sit at the same position and read the same
        // weights, so they take the same branch in every layer. `merge` and
        // `capture` are step-level too.
        let merge = std::env::var("DS4_V41_MERGE").map(|v| v != "0").unwrap_or(false);
        let b = |n: &str| format!("blk.{il}.{n}");
        // The merge can only drop the project's host read on a layer where the
        // output chain really ENCODES INTO the project's buffer. That is the
        // fused output arm. The unfused arm runs `attention_output_chain` on the
        // host, takes `block` back from a round trip, encodes into a buffer of
        // its own and hands the carrier straight back untouched. Opening the
        // carrier anyway left the caller committing a buffer that held only the
        // project, so the five vectors read back as zeros and every logit went
        // to 0.0 (129280 of 129280 floats, at N=1 and N=4). This is the
        // `out_fused` condition below, and it must be decided BEFORE
        // `need_host`, because `need_host` is what opens the carrier.
        let merge_fuses =
            phase_on(PHASE_ATTN_OUT) && w.plain(&b("hc_ffn_fn.weight"))?.1 == PlainWeight::F32;
        let need_host =
            !merge || capture || !merge_fuses || host_settle_on_attention(il, pos);
        let ratio = compress_ratio(il);
        let n_comp = if ratio != 0 { (pos + 1) / ratio } else { 0 };
        let own = v41_gpu::cache_owner(il as usize);
        let window_slot = (pos % 128) as usize;
        let (hcw, hck) = w.plain(&b("hc_attn_fn.weight"))?;
        let (qaw, qak) = w.plain(&b("attn_q_a.weight"))?;
        let (qbw, qbk) = w.plain(&b("attn_q_b.weight"))?;
        let (kvw, kvk) = w.plain(&b("attn_kv.weight"))?;
        let hc_attn_scale = w.f32v(&b("hc_attn_scale.weight"))?;
        let hc_attn_base = w.f32v(&b("hc_attn_base.weight"))?;
        let attn_norm_w = w.f32v(&b("attn_norm.weight"))?;
        let attn_q_a_norm_w = w.f32v(&b("attn_q_a_norm.weight"))?;
        let attn_kv_a_norm_w = w.f32v(&b("attn_kv_a_norm.weight"))?;
        let (fw, fk) = w.plain(&b("hc_ffn_fn.weight"))?;
        // The mix weight's type decides whether the output chain fuses at all,
        // and the attention can only ride in that chain's buffer when it does.
        // Both are functions of `il`, not of a token.
        let out_fused = phase_on(PHASE_ATTN_OUT) && fk == PlainWeight::F32;
        let attn_chained = phase_on(PHASE_ATTN_HEADS) && out_fused;
        let oa = b("attn_output_a.weight");
        let ob = b("attn_output_b.weight");
        let ty = w.ttype(&oa)?;
        let groups = shape.n_out_group as usize;
        let rank = shape.n_lora_o as usize;
        let heads_len = (n_head * head_dim) as usize;
        // `low_arm` is a function of the weight TYPE and the shape, not of a
        // token, so one value serves all N slots. It borrows the weight bytes
        // immutably (`AttnOutLow` is `Copy`); the per-slot loop only reads them.
        let low_arm = if ty == GgmlType::Q8_0 {
            AttnOutLow::FusedQ8 {
                weight: w.typed(&oa, GgmlType::Q8_0)?,
                group_dim: 4096,
                rank: shape.n_lora_o,
                n_groups: shape.n_out_group,
            }
        } else {
            // His fused kernel is a BLOCK-DIAGONAL projection, not a dense one.
            // It takes `group_dim = 4096`, `rank = n_lora_o`, `n_groups =
            // n_out_group` and asserts `heads.len() == n_groups * group_dim` --
            // 8 x 4096 = 32768 head floats, each group mapping its OWN
            // 4096-slice to 1024 outputs. A dense 4096 -> 8192 matvec is a
            // different linear map and would also have been handed 32768 inputs
            // for an in_dim of 4096, so the first version of this fallback
            // failed loudly rather than quietly. It is eight matvecs over a
            // group-major weight.
            let (aw, _) = w.plain(&oa)?;
            if heads_len % groups != 0 {
                bail!("{heads_len} head floats do not split into {groups} groups");
            }
            let group_dim = heads_len / groups;
            let bs = ty.block_size();
            if bs == 0 || group_dim % bs != 0 {
                bail!("a group of {group_dim} weights is not whole {ty:?} blocks of {bs}");
            }
            let row_bytes = group_dim / bs * ty.type_size();
            let stride = rank * row_bytes;
            if aw.len() < groups * stride {
                bail!(
                    "attn_output_a is {} B, and {groups} groups x {rank} rows x {row_bytes} B \
                     needs {}",
                    aw.len(),
                    groups * stride
                );
            }
            AttnOutLow::Grouped {
                weight: aw,
                ty,
                groups: groups as u32,
                group_dim: group_dim as u32,
                rank: rank as u32,
            }
        };
        // `fused_attn_output` is the same for every slot -- it is decided by
        // `ty`, which is a property of the layer -- so it is recorded once and
        // copied into each report below.
        let fused_attn_output = ty == GgmlType::Q8_0;
        let (bw, bk) = w.plain(&ob)?;
        let (gate_inp, gate_kind) = w.plain(&b("ffn_gate_inp.weight"))?;
        let exp_bias = w.f32v(&b("exp_probs_b.bias"))?;
        let hc_ffn_scale = w.f32v(&b("hc_ffn_scale.weight"))?;
        let hc_ffn_base = w.f32v(&b("hc_ffn_base.weight"))?;
        let ffn_norm_w = w.f32v(&b("ffn_norm.weight"))?;
        let route_chained = phase_on(PHASE_ROUTER);
        let router_after_chained = phase_on(PHASE_ROUTER_AFTER) && route_chained && out_fused;
        let (gw, gk) = w.plain(&b("ffn_gate_shexp.weight"))?;
        let (uw, uk) = w.plain(&b("ffn_up_shexp.weight"))?;
        let (dw, dk) = w.plain(&b("ffn_down_shexp.weight"))?;
        let (cpu_gate_ty, _, cpu_down_ty) = src.expert_types(il as usize)?;
        let cpu_moe = !matches!(
            cpu_gate_ty,
            GgmlType::IQ1_S | GgmlType::IQ1_M | GgmlType::IQ2_XXS | GgmlType::IQ2_XS
        ) || !matches!(
            cpu_down_ty,
            GgmlType::IQ1_S | GgmlType::IQ1_M | GgmlType::IQ2_XXS | GgmlType::IQ2_XS | GgmlType::Q2_K
        );
        let (gate_ty, up_ty, down_ty) = src.expert_types(il as usize)?;
        if gate_ty != up_ty {
            bail!("layer {il}: gate is {gate_ty:?} but up is {up_ty:?}; no paired arm takes that");
        }
        let quant = MoeExpertQuant {
            gate_up: gate_ty,
            down: down_ty,
        };
        let span_gate = ExpertSpan {
            bytes: src.span(&b("ffn_gate_exps.weight"))?.bytes,
            offset: 0,
        };
        let span_up = ExpertSpan {
            bytes: src.span(&b("ffn_up_exps.weight"))?.bytes,
            offset: 0,
        };
        let span_down = ExpertSpan {
            bytes: src.span(&b("ffn_down_exps.weight"))?.bytes,
            offset: 0,
        };

        // The compressor cluster, at the four kv sources. `publishing` and the
        // gate case are encoded from `pos`, so every slot uses the same shape.
        let compressor = if kv_source(il) {
            let (ckw, ckk) = w.plain(&b("attn_compressor_kv.weight"))?;
            let publishing = (pos + 1) % ratio == 0;
            let cgw = if ratio == 2 {
                Some(w.plain(&b("attn_compressor_gate.weight"))?)
            } else {
                None
            };
            let (cnw, ikp, knw) = if publishing {
                (
                    Some(w.f32v(&b("attn_compressor_norm.weight"))?),
                    Some(w.plain(&b("indexer.attn_k.weight"))?),
                    Some(w.f32v(&b("indexer.k_norm.weight"))?),
                )
            } else {
                (None, None, None)
            };
            Some((ckw, ckk, publishing, cgw, cnw, ikp, knw))
        } else {
            None
        };

        // The indexer's weights, when this layer has one and there is something
        // to select from. `idx_chained` decides whether the score buffer is the
        // one the projection chain left open, which is an `il`/`pos` question.
        let indexer = if n_comp != 0 && index_source(il) {
            let (iqw, iqk) = w.plain(&b("indexer.attn_q_b.weight"))?;
            let (ipw, ipk) = w.plain(&b("indexer.proj.weight"))?;
            Some((iqw, iqk, ipw, ipk, phase_on(PHASE_INDEXER)))
        } else {
            None
        };
        let gather_chained = phase_on(PHASE_GATHER);
        let sinks = w.f32v(&b("attn_sinks.weight"))?;

        // PHASE A. Each slot opens its own project chain -- the encodings
        // differ by slot (different `residual`/`pre` uploads, a different
        // window mirror) -- runs its attention and output chain, and commits
        // the buffer the router rode in. What is shared across the slots is the
        // WAIT: the queue is serial, so once the last slot's buffer has
        // completed every earlier one has too, and one wait per layer replaces
        // N. Everything phase B reads back is stashed per slot here.
        struct SlotPhaseA {
            block: Vec<f32>,
            after_attn: Vec<f32>,
            ffn_split: Vec<f32>,
            ffn_norm: Vec<f32>,
            sel_handle: RouterSelectionHandle,
            attn_after: Option<crate::v41_bridge::AttnAfterBuffers>,
            sel_was_chained: bool,
            logits_sep: Vec<f32>,
        }
        let mut phase_a: Vec<SlotPhaseA> = Vec::with_capacity(n_tokens);
        // Slots whose MoE tail was NOT chained, with their own (block,
        // after_attn, ffn_split). Folded in ONE submission at the end of the
        // layer; see the call to `round_then_expand_n`.
        let mut pending_tail: Vec<(usize, Vec<f32>, Vec<f32>, Vec<f32>)> =
            Vec::with_capacity(n_tokens);
        // The committed-but-unwaited buffers, in slot order. Waiting on the LAST
        // one is sufficient and is the whole point of the split: the queue is
        // serial, so completion of the last implies completion of the rest.
        let mut phase_a_cbs: Vec<metal::CommandBuffer> = Vec::with_capacity(n_tokens);
        // The ONE command buffer phase A opens per layer, when it opens one at
        // all. `None` until the first slot that actually produces a buffer: the
        // settled arm above hands `cb_in` back without ever opening one, so
        // slot 0's buffer cannot be assumed to exist and a slot is not required
        // to open one. A slot that finds the carrier set encodes into it and
        // gets it back; a slot that finds it empty may open one, which then
        // becomes the carrier for every later slot. Nothing is committed until
        // the layer boundary, so what the slots share is one SUBMISSION per
        // layer -- not one command buffer's worth of work: the per-slot uploads
        // stay per slot (`upload_cursor` is only ever cleared by the single
        // wait at the boundary), and every encode is ordered against the work
        // already in the buffer by the encoders it passes through.
        // Round 6 step 3 (opt-in, DS4_V41_BATCH_PROJECT=1): run every slot's
        // engram, HC mix+norm and attention project in ONE submission, with
        // q_a / q_b / kv streamed once for all N rows. Only the host-readback
        // form exists, so it is taken only where the per-slot call would read
        // back anyway (need_host).
        // CRSI round 23, lever 1 (opt-in, DS4_V41_BATCH_PROJ=1): shared weight
        // reads on the served config. It turns on the host-readback batch above
        // AND its chained twin below, which is the arm config D takes on the 32
        // layers that do not settle on the host (DS4_V41_MERGE=1 with the fused
        // output chain and chained heads). There the per-slot walk opens one
        // "attn_project" buffer per slot and streams q_a / q_b / kv once per
        // slot; the twin encodes every slot's mix+norm and ONE N-row projection
        // into a single buffer that it hands, still open, to slot 0's output
        // chain -- the buffer slot 0 would have opened itself. Slots 1.. get the
        // carrier exactly as the per-slot project's Passenger arm returns it
        // (None when there is no open carrier, so their output chain opens its
        // own). Every slot's inputs are its own host residual/gates and its own
        // window, so moving their projection ahead of slot 0's attention changes
        // no value; the N-row kernels are the single-row kernels on the grid-y
        // token axis (gated 0 differ).
        let batch_proj = n_tokens > 1 && std::env::var("DS4_V41_BATCH_PROJ").as_deref() == Ok("1");
        let batch_project = n_tokens > 1
            && need_host
            && (std::env::var("DS4_V41_BATCH_PROJECT").as_deref() == Ok("1") || batch_proj)
            && phase_on(crate::v41_bridge::PHASE_PROJECT)
            && hck == PlainWeight::F32
            // Only arms with a gated token axis; a Q8_0 projection layer keeps
            // the per-slot path (the first gate run refused exactly that).
            && [qak, qbk, kvk].iter().all(|k| {
                matches!(k, PlainWeight::Q5_K | PlainWeight::Q6_K | PlainWeight::Q8_0 | PlainWeight::F32 | PlainWeight::BF16)
            });
        // The chained twin: only where the per-slot project would take its
        // chained arm (PHASE_PROJECT on, F32 mix) AND the attention rides the
        // output chain's buffer (attn_chained), so nothing reads q on the host
        // between the project and the commit of the buffer that carries it.
        let batch_project_open = batch_proj
            && !need_host
            && attn_chained
            && phase_on(crate::v41_bridge::PHASE_PROJECT)
            && hck == PlainWeight::F32
            && [qak, qbk, kvk].iter().all(|k| {
                matches!(k, PlainWeight::Q5_K | PlainWeight::Q6_K | PlainWeight::Q8_0 | PlainWeight::F32 | PlainWeight::BF16)
            });
        let mut pre_open_cb: Option<metal::CommandBuffer> = None;
        // Round 7 (opt-in, DS4_V41_BATCH_ATTN_OUT=1): the attention output, the
        // HC expand + mix+norm and the router logits for every slot in ONE
        // submission (attention_output_mix_batch). Only on the arm the per-slot
        // walk takes by default: host readback, unfused output chain, router
        // and its selection not chained.
        let batch_out = n_tokens > 1
            && need_host
            && !out_fused
            && !attn_chained
            && !route_chained
            && !router_after_chained
            && phase_on(crate::v41_bridge::PHASE_AFTER_ATTN)
            && fk == PlainWeight::F32
            && std::env::var("DS4_V41_FUSED_ATTN_OUT").as_deref() != Ok("0")
            && std::env::var("DS4_V41_BATCH_ATTN_OUT").as_deref() == Ok("1")
            && [bk, gate_kind].iter().all(|k| {
                matches!(k, PlainWeight::Q5_K | PlainWeight::Q6_K | PlainWeight::Q8_0 | PlainWeight::F32 | PlainWeight::BF16)
            });
        // Per slot, what the batched output needs: (heads, residual, attn_split, split_dev).
        let mut out_stash: Vec<(Vec<f32>, Vec<f32>, Vec<f32>, metal::Buffer)> = Vec::new();
        // The same lever's router half (DS4_V41_BATCH_PROJ_ROUTER=0 turns it off
        // for attribution): where the logits are computed on the host and the
        // selection is not chained, the per-slot walk pays one "matvec_f32"
        // submission + wait and one "router" submission + wait per slot. Here
        // the N ffn_norm rows go through ONE N-row logits matvec (F32/BF16:
        // the gated grid-y token axis) and the N router selections ride one
        // passenger buffer, committed with the layer's single wait, the same
        // encode the own-buffer arm runs.
        let defer_router = batch_proj
            && std::env::var("DS4_V41_BATCH_PROJ_ROUTER").as_deref() != Ok("0")
            && !batch_out
            && out_fused
            && attn_chained
            && !route_chained
            && !router_after_chained
            && matches!(gate_kind, PlainWeight::F32 | PlainWeight::BF16);
        let mut deferred_router: Vec<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)> =
            Vec::with_capacity(n_tokens);
        let mut pre_projected: Vec<Option<(Vec<f32>, metal::Buffer, crate::v41_bridge::HcProject)>> =
            (0..n_tokens).map(|_| None).collect();
        if batch_project || batch_project_open {
            let mut res_after: Vec<Vec<f32>> = Vec::with_capacity(n_tokens);
            let mut wins: Vec<metal::Buffer> = Vec::with_capacity(n_tokens);
            for i in 0..n_tokens {
                let mut residual = residuals[i].clone();
                if engram_layer(il) {
                    let ei = if il == 1 { 0 } else { 1 };
                    let rows = engram_rows_per_slot[i]
                        .get(ei)
                        .with_context(|| format!("no engram rows for layer {il} (index {ei})"))?;
                    let (wb, kind) = w.plain(&b("engram_kv.weight"))?;
                    let kv = bridge.matmul_plain_round(wb, kind, rows.len() as u32, 5 * d, rows)?;
                    let (q_norm, k_norm) = w.engram_norms(il)?;
                    residual = bridge.engram_add(&residual, &kv, &q_norm, &k_norm, d, eps)?;
                    tap.see(pos, il, Stage::EngramResidual, &residual)?;
                }
                wins.push(bridge.ensure_window(
                    slot_of[i],
                    il as usize,
                    &states[i].window[il as usize],
                    head_dim,
                )?);
                res_after.push(residual);
            }
            let res_refs: Vec<&[f32]> = res_after.iter().map(|v| v.as_slice()).collect();
            let gate_refs: Vec<&[f32]> = pres.iter().map(|v| v.as_slice()).collect();
            let win_refs: Vec<(&metal::Buffer, usize)> = wins.iter().map(|b| (b, window_slot)).collect();
            let projs = if batch_project_open {
                let (projs, cb) = bridge.hc_mix_norm_then_project_batch_open(
                    &res_refs, &gate_refs, &win_refs, hcw, hck, &hc_attn_scale, &hc_attn_base,
                    &attn_norm_w, hc, SINKHORN_ITERS, HC_EPS, qaw, qak, &attn_q_a_norm_w, qbw,
                    qbk, kvw, kvk, &attn_kv_a_norm_w, d, shape.n_lora_q, n_head, head_dim, pos,
                    ratio != 0, eps, 1,
                )?;
                pre_open_cb = Some(cb);
                projs
            } else {
                bridge.hc_mix_norm_then_project_batch(
                    &res_refs, &gate_refs, &win_refs, hcw, hck, &hc_attn_scale, &hc_attn_base,
                    &attn_norm_w, hc, SINKHORN_ITERS, HC_EPS, qaw, qak, &attn_q_a_norm_w, qbw,
                    qbk, kvw, kvk, &attn_kv_a_norm_w, d, shape.n_lora_q, n_head, head_dim, pos,
                    ratio != 0, eps, 1,
                )?
            };
            drop(res_refs);
            for (i, ((r, wb), p)) in res_after.into_iter().zip(wins).zip(projs).enumerate() {
                pre_projected[i] = Some((r, wb, p));
            }
        }
        let mut carrier: Option<metal::CommandBuffer> = None;
        // DS4_V41_BATCH_CHAIN=1 (opt-in): bring D's submission chaining to the
        // batched walk, one submission per layer phase for ALL slots.
        //
        // `chain_b`: the router + routed MoE + MoE tail of every slot in ONE
        // command buffer (`router_then_routed_moe_n`), which is what the single
        // walk's DEVICE_ROUTE arm runs per token, slot after slot. Same condition
        // as the single walk's `device_route` (plus the tail it chains), so the
        // per-slot kernels are the single walk's under D. Replaces, per layer, N
        // logits matvecs, N routers, N routed MoEs, the batched shared expert and
        // the batched tail.
        //
        // `chain_a`: every slot's project + attention + output chain in ONE
        // carrier, committed once at the layer boundary. The output chain is told
        // not to commit (`with_after_attn_deferred`) and hands back its read
        // handle; the five vectors are read after the layer's single wait, which
        // `chain_b` is the only consumer of (hence chain_a needs chain_b). The
        // attention of every slot is encoded AFTER the slot loop, so on a layer
        // whose project or compressor/indexer settle on the host (and so wait,
        // which resets the upload pool) no upload of an uncommitted buffer is
        // live across those waits. On a non-settling layer the projects ride the
        // carrier too. Not taken on an engram layer that does not settle (the
        // engram matvec waits between slots while the carrier holds a project),
        // nor when capturing (taps would see the deferred, empty vectors).
        let batch_chain = n_tokens > 1
            && std::env::var("DS4_V41_BATCH_CHAIN").as_deref() == Ok("1");
        let chain_b = batch_chain
            && std::env::var("DS4_V41_DEVICE_ROUTE").as_deref() == Ok("1")
            && std::env::var("DS4_V41_EXPERT_CACHE").as_deref() == Ok("0")
            && std::env::var("DS4_V41_MOE_SLAB").as_deref() == Ok("0")
            && !route_chained
            && !router_after_chained
            && !cpu_moe
            && !batch_out
            && phase_on(PHASE_MOE_TAIL);
        let merge_moe_cb = !chain_b
            && !cpu_moe
            && n_tokens > 1
            && std::env::var("DS4_V41_MERGE_MOE_CB").as_deref() == Ok("1");
        // DS4_V41_BATCH_CHAIN_PROJ=1 (opt-in, needs BATCH_PROJ=1 and
        // BATCH_CHAIN=1): let chain_a run on the layers where the N-row project
        // left its buffer open (batch_project_open). That buffer is handed to
        // slot 0 as its project's `cb`, so the chain_a stash makes it the
        // carrier and every slot's deferred attention + output chain encodes
        // into it; the layer commits it once before chain_b. The engram
        // exclusion does not apply there: on that arm every slot's engram
        // matvec (and its wait) runs in the pre-pass BEFORE the buffer is
        // opened, so no wait falls while the carrier holds uploads.
        let chain_proj = batch_project_open
            && std::env::var("DS4_V41_BATCH_CHAIN_PROJ").as_deref() == Ok("1");
        let chain_a = batch_chain
            && !capture
            && attn_chained
            && gather_chained
            && !batch_project
            && (!batch_project_open || chain_proj)
            && phase_on(crate::v41_bridge::PHASE_PROJECT)
            && hck == PlainWeight::F32
            && (chain_proj || !(engram_layer(il) && !need_host));
        let batch_attn_out = chain_a
            && n_tokens > 1
            && std::env::var("DS4_V41_BATCH_ATTN_OUT").as_deref() == Ok("1");
        chained_a_layers += chain_a as u32;
        chained_b_layers += chain_b as u32;
        // Per slot, in slot order: what the deferred attention needs.
        let mut chain_stash: Vec<(
            Vec<f32>,
            Vec<f32>,
            metal::Buffer,
            metal::Buffer,
            metal::Buffer,
            Option<metal::CommandBuffer>,
        )> = Vec::new();
        // DS4_V41_BATCH_INDEXER (default ON since round 42; =0 opts out): on an indexer layer phase A runs in two
        // passes. Pass 1 does every slot's project, compressor and indexer SUBMIT;
        // pass 2 collects each slot's selection and runs its gather, attention and
        // output chain. N slots then pay one indexer wait instead of N. Every value a
        // slot computes is its own, so only the order of independent work changes.
        let batch_indexer = n_tokens > 1
            && std::env::var("DS4_V41_BATCH_INDEXER").as_deref() != Ok("0")
            && std::env::var("DS4_V41_INDEXER_TOPK_FUSED").as_deref() != Ok("0")
            && indexer.as_ref().map_or(false, |t| t.4);
        struct SlotMid {
            residual: Vec<f32>,
            window_dev: metal::Buffer,
            proj: crate::v41_bridge::HcProject,
            attn_split: Vec<f32>,
            norm: Vec<f32>,
            pending: crate::v41_bridge::IndexerPending,
        }
        let mut mids: Vec<Option<SlotMid>> = (0..n_tokens).map(|_| None).collect();
        let passes: &[u8] = if batch_indexer { &[1, 2] } else { &[0] };
        for &pass in passes {
        for i in 0..n_tokens {
            let slot = slot_of[i];
            let state = &mut *states[i];
            let (mut residual, window_dev, proj, attn_split, norm) = if pass == 2 {
                let m = mids[i].take().context("batched indexer: no pass-one state for this slot")?;
                let (scores, fused_ids) = bridge.indexer_select_collect(m.pending)?;
                tap.see(pos, il, Stage::IndexScores, &scores)?;
                state.selected_comp = match fused_ids {
                    Some(ids) => ids,
                    None => bridge.indexer_topk(&scores, n_comp.min(512))?,
                };
                (m.residual, m.window_dev, m.proj, m.attn_split, m.norm)
            } else {
            let mut pending_ix: Option<crate::v41_bridge::IndexerPending> = None;
            let engram_rows = engram_rows_per_slot[i];
            let pre_i: &mut Vec<f32> = pres[i];
            // Round 6 step 3: a slot whose mix+project ran in the layer's
            // batched pre-pass takes its residual, window and projection from
            // there; every other slot runs the per-slot code below unchanged.
            let (mut residual, window_dev, mut proj) = if let Some((r, wb, mut p)) = pre_projected[i].take() {
                if batch_project_open {
                    // The buffer the per-slot project would have returned: the
                    // batched one for the first slot (it opened nothing else,
                    // carrier is None there), else the open carrier, if any.
                    debug_assert!(p.cb.is_none());
                    p.cb = pre_open_cb.take().or_else(|| carrier.clone());
                }
                (r, wb, p)
            } else {
            let mut residual = residuals[i].clone();

            // ds41_graph_before_attention: the engram, then the HC mix.
            if engram_layer(il) {
                let ei = if il == 1 { 0 } else { 1 };
                let rows = engram_rows
                    .get(ei)
                    .with_context(|| format!("no engram rows for layer {il} (index {ei})"))?;
                let (wb, kind) = w.plain(&b("engram_kv.weight"))?;
                let kv = bridge.matmul_plain_round(wb, kind, rows.len() as u32, 5 * d, rows)?;
                let (q_norm, k_norm) = w.engram_norms(il)?;
                residual = bridge.engram_add(&residual, &kv, &q_norm, &k_norm, d, eps)?;
                tap.see(pos, il, Stage::EngramResidual, &residual)?;
            }

            let window_dev =
                bridge.ensure_window(slot, il as usize, &state.window[il as usize], head_dim)?;
            let proj = bridge.hc_mix_norm_then_project(
                &residual,
                hcw,
                hck,
                &hc_attn_scale,
                &hc_attn_base,
                pre_i,
                &attn_norm_w,
                hc,
                SINKHORN_ITERS,
                HC_EPS,
                qaw,
                qak,
                &attn_q_a_norm_w,
                qbw,
                qbk,
                kvw,
                kvk,
                &attn_kv_a_norm_w,
                d,
                shape.n_lora_q,
                n_head,
                head_dim,
                pos,
                ratio != 0,
                eps,
                1,
                Some((&window_dev, window_slot)),
                need_host,
                // The carrier, when an earlier slot opened one. `Passenger`
                // borrows it so it stays `carrier`'s to keep: if this slot's
                // project takes the unchained arm, which encodes nothing, the
                // handle comes back in `proj.cb_open` and the next stage still
                // has it. Committing it here on either arm would be wrong -- on
                // the chained arm it has the output chain and the MoE still to
                // come, and on the unchained arm nothing has been written to it.
                match carrier.as_ref() {
                    Some(c) => carry::Buffers::Passenger(c),
                    None => carry::Buffers::None,
                },
            )?;
            (residual, window_dev, proj)
            };
            if let Some(back) = proj.cb_open.take() {
                // The project encoded nothing and handed the carrier straight
                // back. Re-seating it is not bookkeeping: without it the slot
                // would fall through with `carrier` empty, open a fresh buffer
                // for the attention, and pay the second submission this merge
                // exists to remove.
                debug_assert!(proj.cb.is_none());
                carrier = Some(back);
            }
            let attn_split = std::mem::take(&mut proj.split);
            let norm = std::mem::take(&mut proj.norm);
            let qr = std::mem::take(&mut proj.qr);
            if need_host {
                tap.see(pos, il, Stage::AttnNorm, &norm)?;
                tap.see(pos, il, Stage::AttnSplit, &attn_split)?;
                tap.see(pos, il, Stage::AttnQr, &qr)?;
            }

            // ds41_attention_publish, at the four kv sources.
            if let Some((ckw, ckk, publishing, cgw, cnw, ikp, knw)) = compressor.as_ref() {
                // `PlainWeight` is `Copy`, and the cluster is shared by every
                // slot, so the reference is copied out rather than re-derived.
                let (ckw, ckk, publishing) = (*ckw, *ckk, *publishing);
                let cgw = cgw.as_ref().map(|(a, k)| (*a, *k));
                let cnw = cnw.as_ref();
                let ikp = ikp.as_ref().map(|(a, k)| (*a, *k));
                let knw = knw.as_ref();
                if phase_on(PHASE_COMPRESSOR) {
                    let out = bridge.compressor_publish(
                        ckw,
                        ckk,
                        // Ratio 1 rounds, ratio 2 does not -- his behaviour,
                        // not a choice here.
                        ratio == 1,
                        cgw,
                        &norm,
                        d,
                        head_dim,
                        &state.prev_kv[own],
                        &state.prev_score[own],
                        pos,
                        match (cnw, ikp, knw) {
                            (Some(nw), Some((ikw, ikk)), Some(kn)) => Some(CompressorPublish {
                                norm_weight: nw,
                                ik_weight: &ikw,
                                ik_kind: ikk,
                                ik_norm_weight: kn,
                                idx_dim,
                                rope_pos: pos + 1 - ratio,
                                compressed: ratio != 0,
                                eps,
                            }),
                            _ => None,
                        },
                    )?;
                    // His `last_even = (start + rows - 1) & ~1` with rows = 1
                    // is `pos & ~1`, so the pair half is copied only on EVEN
                    // positions.
                    if ratio == 2 && pos % 2 == 0 {
                        state.prev_kv[own] = out.pool_kv.clone();
                        state.prev_score[own] = out
                            .score
                            .clone()
                            .context("the gate matvec was asked for but no score came back")?;
                    }
                    if let Some((ik, latent)) = out.published {
                        state.index_cache[own].extend_from_slice(&ik);
                        state.compressed[own].extend_from_slice(&latent);
                    }
                } else {
                    // Ratio 1 rounds, ratio 2 does not -- his behaviour, not a
                    // choice here -- so the fused call is used only where the
                    // round happens.
                    let pool_kv = if ratio == 1 {
                        bridge.matmul_plain_round(ckw, ckk, d, head_dim, &norm)?
                    } else {
                        bridge.matmul_plain(ckw, ckk, d, head_dim, &norm)?
                    };
                    let mut latent = pool_kv.clone();
                    if ratio == 2 {
                        let (cgw, cgk) = w.plain(&b("attn_compressor_gate.weight"))?;
                        let score = bridge.matmul_plain(cgw, cgk, d, head_dim, &norm)?;
                        if let Some(pooled) = bridge.pool2(
                            &pool_kv,
                            &score,
                            &state.prev_kv[own],
                            &state.prev_score[own],
                            head_dim,
                            pos,
                        )? {
                            latent = pooled;
                        }
                        // His `last_even = (start + rows - 1) & ~1` with
                        // rows = 1 is `pos & ~1`, and the copy happens only
                        // when that is >= start, i.e. on EVEN positions.
                        if pos % 2 == 0 {
                            state.prev_kv[own] = pool_kv.clone();
                            state.prev_score[own] = score.clone();
                        }
                    }
                    if publishing {
                        let rope_pos = pos + 1 - ratio;
                        latent = bridge.rms_norm_weight_bf16(
                            &latent,
                            &w.f32v(&b("attn_compressor_norm.weight"))?,
                            eps,
                        )?;
                        let (ikw, ikk) = w.plain(&b("indexer.attn_k.weight"))?;
                        let mut ik = bridge.matmul_then_norm(
                            ikw,
                            ikk,
                            head_dim,
                            idx_dim,
                            &latent,
                            &w.f32v(&b("indexer.k_norm.weight"))?,
                            eps,
                        )?;
                        bridge.rope_pair_then_quantize(
                            &mut ik,
                            idx_dim,
                            1,
                            Some(2),
                            &mut latent,
                            head_dim,
                            1,
                            Some(3),
                            rope_pos,
                            ratio != 0,
                            false,
                        )?;
                        state.index_cache[own].extend_from_slice(&ik);
                        state.compressed[own].extend_from_slice(&latent);
                    }
                }
            }

            // ds41_attention_select_published + pick.
            if let Some((iqw, iqk, ipw, ipk, idx_chained)) = indexer.as_ref() {
                let (iqw, iqk, ipw, ipk, idx_chained) = (*iqw, *iqk, *ipw, *ipk, *idx_chained);
                // Empty in the chained arm, so nothing may be sized from them.
                let (iq, iw) = if idx_chained {
                    (Vec::new(), Vec::new())
                } else {
                    let mut iq = bridge.matmul_plain_round(
                        iqw,
                        iqk,
                        shape.n_lora_q,
                        idx_heads * idx_dim,
                        &qr,
                    )?;
                    bridge.rope_then_quantize(
                        &mut iq,
                        idx_dim,
                        idx_heads,
                        pos,
                        ratio != 0,
                        false,
                        2,
                    )?;
                    let iw = bridge.matmul_plain_round(ipw, ipk, d, idx_heads, &norm)?;
                    (iq, iw)
                };
                let key_dev = bridge.sync_key_cache(slot, own, &state.index_cache[own], idx_dim)?;
                if pass == 1 {
                    // DS4_V41_BATCH_INDEXER pass one: commit this slot's score + top-k and
                    // move on; pass two reads it after the queue has drained every slot.
                    pending_ix = Some(bridge.indexer_select_submit(
                        &state.index_cache[own],
                        &key_dev,
                        n_comp,
                        idx_heads,
                        idx_dim,
                        1.0 / 64.0,
                        IndexerChain {
                            q_weight: &iqw,
                            q_kind: iqk,
                            qr: &qr,
                            qr_dim: shape.n_lora_q,
                            w_weight: &ipw,
                            w_kind: ipk,
                            norm: &norm,
                            norm_dim: d,
                            pos,
                            compressed: ratio != 0,
                            quant_format: 2,
                        },
                        n_comp.min(512),
                    )?);
                } else {
                    let (scores, fused_ids) = if std::env::var("DS4_V41_INDEXER_TOPK_FUSED").as_deref() != Ok("0") {
                        bridge.indexer_select_one_dev(
                            &iq,
                            &iw,
                            &state.index_cache[own],
                            &key_dev,
                            n_comp,
                            idx_heads,
                            idx_dim,
                            1.0 / 64.0,
                            if idx_chained {
                                Some(IndexerChain {
                                    q_weight: &iqw,
                                    q_kind: iqk,
                                    qr: &qr,
                                    qr_dim: shape.n_lora_q,
                                    w_weight: &ipw,
                                    w_kind: ipk,
                                    norm: &norm,
                                    norm_dim: d,
                                    pos,
                                    compressed: ratio != 0,
                                    quant_format: 2,
                                })
                            } else {
                                None
                            },
                            n_comp.min(512),
                        )?
                    } else {
                        (bridge.indexer_score_one_dev(
                            &iq,
                            &iw,
                            &state.index_cache[own],
                            &key_dev,
                            n_comp,
                            idx_heads,
                            idx_dim,
                            1.0 / 64.0,
                            if idx_chained {
                                Some(IndexerChain {
                                    q_weight: &iqw,
                                    q_kind: iqk,
                                    qr: &qr,
                                    qr_dim: shape.n_lora_q,
                                    w_weight: &ipw,
                                    w_kind: ipk,
                                    norm: &norm,
                                    norm_dim: d,
                                    pos,
                                    compressed: ratio != 0,
                                    quant_format: 2,
                                })
                            } else {
                                None
                            },
                        )?, None)
                    };
                    tap.see(pos, il, Stage::IndexScores, &scores)?;
                    state.selected_comp = match fused_ids {
                        Some(ids) => ids,
                        None => bridge.indexer_topk(&scores, n_comp.min(512))?,
                    };
                }
            }
            if pass == 1 {
                mids[i] = Some(SlotMid {
                    residual,
                    window_dev,
                    proj,
                    attn_split,
                    norm,
                    pending: pending_ix.context("batched indexer: pass one submitted nothing")?,
                });
                continue;
            }
            (residual, window_dev, proj, attn_split, norm)
            };

            let attended = n_comp.min(512);
            let comp_kv = if n_comp != 0 && !gather_chained {
                bridge.gather_kv(
                    &state.compressed[own],
                    &state.selected_comp[..attended as usize],
                    n_comp,
                )?
            } else {
                Vec::new()
            };
            let n_raw = (pos + 1).min(128);
            let raw_start = (pos + 1 - n_raw) % 128;
            let attn_decode = AttentionDecode {
                q: &[],
                q_dev: Some(&proj.q),
                raw_kv: &[],
                raw_kv_dev: Some(&window_dev),
                n_raw,
                raw_cap: 128,
                raw_start,
                comp_kv: &comp_kv,
                sinks: &sinks,
                n_head,
                head_dim,
                round: true,
                gather: if n_comp != 0 && gather_chained {
                    Some(GatherKv {
                        source: &state.compressed[own],
                        ids: &state.selected_comp[..attended as usize],
                        source_rows: n_comp,
                    })
                } else {
                    None
                },
            };
            // In the chained arm the head rows never reach the host, so this is
            // EMPTY and nothing below may size anything from it.
            let mut heads = if attn_chained {
                Vec::new()
            } else {
                bridge.attention_decode_heads_dev(
                    attn_decode.q,
                    attn_decode.q_dev,
                    attn_decode.raw_kv,
                    &window_dev,
                    attn_decode.n_raw,
                    attn_decode.raw_cap,
                    attn_decode.raw_start,
                    attn_decode.comp_kv,
                    attn_decode.sinks,
                    attn_decode.n_head,
                    attn_decode.head_dim,
                    attn_decode.round,
                    attn_decode.gather,
                )?
            };
            let _ = &mut heads;

            // The layer's command buffer, moved out of `proj` so the attention
            // output chain can encode behind the project in it. It is `Some`
            // exactly when the project had no host readback; on the slot that
            // opened it this is that slot's open, on every later slot it is the
            // carrier coming back unchanged.
            if batch_out {
                // The output, mix and router run for all slots after this loop.
                out_stash.push((heads, residual.clone(), attn_split.clone(), proj.split_dev.clone()));
                continue;
            }
            if chain_a {
                // The attention and output chain run after the loop. A project
                // that encoded into a buffer and left it open (no host read)
                // becomes the carrier, so the next slot's project rides it.
                if let Some(cb) = proj.cb.as_ref() {
                    carrier = Some(cb.clone());
                }
                chain_stash.push((residual, attn_split, window_dev, proj.q, proj.split_dev, proj.cb));
                continue;
            }
            let mut proj_cb = proj.cb;
            let (low, block, after_attn, ffn_split, ffn_norm, sel_chained, attn_after, chain_cb) =
                bridge.attention_output_then_after_attention(
                    &mut heads,
                    head_dim,
                    n_head,
                    pos,
                    il,
                    ratio != 0,
                    low_arm,
                    bw,
                    bk,
                    shape.n_out_group * shape.n_lora_o,
                    d,
                    &residual,
                    &attn_split,
                    fw,
                    fk,
                    &hc_ffn_scale,
                    &hc_ffn_base,
                    &ffn_norm_w,
                    d,
                    hc,
                    SINKHORN_ITERS,
                    HC_EPS,
                    eps,
                    if attn_chained {
                        Some(attn_decode)
                    } else {
                        None
                    },
                    if router_after_chained {
                        Some(RouterAfter {
                            gate_inp,
                            kind: gate_kind,
                            n_expert,
                            bias: &exp_bias,
                            n_expert_used: used,
                            expert_weight_scale: EXPERT_WEIGHT_SCALE,
                        })
                    } else {
                        None
                    },
                    Some(&proj.split_dev),
                    proj_cb.take(),
                )?;
            tap.see(pos, il, Stage::AttnLow, &low)?;
            tap.see(pos, il, Stage::Block, &block)?;
            tap.see(pos, il, Stage::AfterAttn, &after_attn)?;
            tap.see(pos, il, Stage::FfnSplit, &ffn_split)?;
            tap.see(pos, il, Stage::FfnNorm, &ffn_norm)?;

            if defer_router && !chain_b {
                // The logits and the selection run for all slots after this
                // loop. Only the carrier bookkeeping the per-slot tail does is
                // kept here, so the layer's commit is unchanged.
                if sel_chained.is_some() || attn_after.is_some() || ffn_norm.len() != d as usize {
                    bail!(
                        "layer {il}: DS4_V41_BATCH_PROJ router arm needs ffn_norm on the host and no \
                         chained selection ({} norm floats)",
                        ffn_norm.len()
                    );
                }
                if let Some(cb) = chain_cb.or_else(|| proj_cb.take()) {
                    phase_a_cbs.push(cb.clone());
                    carrier = Some(cb);
                }
                deferred_router.push((block, after_attn, ffn_split, ffn_norm));
                continue;
            }
            let logits_sep = if route_chained || chain_b {
                Vec::new()
            } else {
                bridge.matmul_plain(gate_inp, gate_kind, d, n_expert, &ffn_norm)?
            };
            let sel_was_chained = sel_chained.is_some();
            let sel_handle = match sel_chained {
                Some(s) => s,
                // DS4_V41_BATCH_CHAIN: selected in phase B, in the MoE's own
                // submission, as the single walk's DEVICE_ROUTE arm does.
                None if chain_b => RouterSelectionHandle::Ready(crate::v41_bridge::RouterSelection {
                    probs: Vec::new(),
                    selected: Vec::new(),
                    weights: Vec::new(),
                    logits: None,
                }),
                None => {
                    // The router rides in the layer's carrier when this slot has
                    // one, and opens `"router"` when it does not. It does NOT
                    // commit on the passenger arm; the `Deferred` handle it returns
                    // resolves after the layer's one wait, like every other chained
                    // arm's.
                    let (sel, back) = bridge.router_select(
                        &logits_sep,
                        &exp_bias,
                        used,
                        EXPERT_WEIGHT_SCALE,
                        if route_chained {
                            Some(RouterLogits {
                                weight: gate_inp,
                                kind: gate_kind,
                                in_dim: d,
                                n_expert,
                                x: &ffn_norm,
                                x_dev: None,
                            })
                        } else {
                            None
                        },
                        match carrier.as_ref() {
                            Some(c) => carry::Buffers::Passenger(c),
                            None => carry::Buffers::None,
                        },
                    )?;
                    // `back` is `Some` exactly when the router was a passenger.
                    // Its selection is only readable after the commit below, so
                    // the handle is built from `sel_dev` rather than from `sel`.
                    // `sel` is `Deferred` on the passenger arm and `Ready` on the
                    // other, so the handle is passed through rather than rebuilt:
                    // the type is what carries "not readable until the layer's
                    // single wait".
                    if let Some(cb) = back {
                        carrier = Some(cb);
                    }
                    sel
                }
            };
            // The buffer to commit is the one that CARRIES the chain, and that
            // is the bridge's return value, not the caller's original handle:
            // `cb_in` is owned, so the bridge moved it in and can only give it
            // back -- `proj_cb` is `None` on both arms once the call returns.
            // Committing `proj_cb` here and trusting that the bridge had kept it
            // alive is what let the router's writes go unsubmitted, so the
            // selection read back as zeros on one layer and garbage on the next.
            // PHASE A does NOT commit here. The handle goes back into the
            // carrier, still OPEN, so the next slot encodes behind this one's
            // work instead of opening and submitting a second buffer; the layer
            // boundary commits the carrier once. Keeping a copy in
            // `phase_a_cbs` is what still names the failing slot below, since a
            // single buffer carries several slots and its status cannot.
            if let Some(cb) = chain_cb.or_else(|| proj_cb.take()) {
                phase_a_cbs.push(cb.clone());
                carrier = Some(cb);
            }
            phase_a.push(SlotPhaseA {
                block,
                after_attn,
                ffn_split,
                ffn_norm,
                sel_handle,
                attn_after,
                sel_was_chained,
                logits_sep,
            });
        }
        }

        if !deferred_router.is_empty() {
            let ne = n_expert as usize;
            let mut x = Vec::with_capacity(deferred_router.len() * d as usize);
            for e in &deferred_router {
                x.extend_from_slice(&e.3);
            }
            // A carrier still open here would hold uploads from the pooled
            // buffers, and the logits matvec's wait below clears the pool's
            // cursors, so the router's uploads could overwrite them before the
            // carrier ran. No reachable config leaves one open (the output chain
            // commits whenever the router is not chained), but settle it first
            // if one ever is: the values are the same, only the sync is earlier.
            if let Some(cb) = carrier.take() {
                cb.commit();
                bridge.wait_and_charge_gpu(&cb);
            }
            let logits_all =
                bridge.matmul_plain_n(gate_inp, gate_kind, d, n_expert, &x, deferred_router.len() as u32)?;
            if carrier.is_none() {
                carrier = Some(bridge.open_command_buffer("router"));
            }
            for (i, (block, after_attn, ffn_split, ffn_norm)) in deferred_router.drain(..).enumerate() {
                let logits_sep = logits_all[i * ne..(i + 1) * ne].to_vec();
                let (sel_handle, back) = bridge.router_select(
                    &logits_sep,
                    &exp_bias,
                    used,
                    EXPERT_WEIGHT_SCALE,
                    None,
                    match carrier.as_ref() {
                        Some(c) => carry::Buffers::Passenger(c),
                        None => carry::Buffers::None,
                    },
                )?;
                if let Some(cb) = back {
                    carrier = Some(cb);
                }
                phase_a.push(SlotPhaseA {
                    block,
                    after_attn,
                    ffn_split,
                    ffn_norm,
                    sel_handle,
                    attn_after: None,
                    sel_was_chained: false,
                    logits_sep,
                });
            }
        }
        if batch_attn_out {
            // BATCH_ATTN_OUT: reorder the chain_a encoding so that O_proj runs
            // as a single N-row matvec (weight read once) instead of per-slot.
            //
            // Phase 1: per-slot attention + rope + low-rank → lbufs
            // Blit: copy lbufs → stacked_low
            // Phase 2: batched O_proj (encode_matmul_plain_n)
            // Phase 3: per-slot HC_expand + mix_norm + router
            //
            // All in ONE carrier CB, one commit at the layer boundary.
            let low_dim = (shape.n_out_group * shape.n_lora_o) as usize;
            let shared = metal::MTLResourceOptions::StorageModeShared;
            let stash: Vec<_> = chain_stash.drain(..).collect();
            let n_slots = stash.len();

            // Collect per-slot data we need for phase 3.
            struct SlotCtx {
                residual: Vec<f32>,
                split_dev: metal::Buffer,
            }
            let mut lbufs: Vec<metal::Buffer> = Vec::with_capacity(n_slots);
            let mut slot_ctx: Vec<SlotCtx> = Vec::with_capacity(n_slots);

            // Phase 1: per-slot attention + low-rank into the carrier CB.
            for (i, (residual, _attn_split, window_dev, q_dev, split_dev, proj_cb)) in
                stash.into_iter().enumerate()
            {
                let state: &V41State = &*states[i];
                let attended = n_comp.min(512);
                let n_raw = (pos + 1).min(128);
                let raw_start = (pos + 1 - n_raw) % 128;
                let attn_decode = AttentionDecode {
                    q: &[],
                    q_dev: Some(&q_dev),
                    raw_kv: &[],
                    raw_kv_dev: Some(&window_dev),
                    n_raw,
                    raw_cap: 128,
                    raw_start,
                    comp_kv: &[],
                    sinks: &sinks,
                    n_head,
                    head_dim,
                    round: true,
                    gather: if n_comp != 0 {
                        Some(GatherKv {
                            source: &state.compressed[own],
                            ids: &state.selected_comp[..attended as usize],
                            source_rows: n_comp,
                        })
                    } else {
                        None
                    },
                };
                // First slot takes the proj CB or existing carrier; later slots
                // reuse the same carrier since all encode into one CB.
                if i == 0 {
                    let cb_in = proj_cb.or_else(|| carrier.take());
                    let owned = match cb_in {
                        Some(c) => c,
                        None => bridge.command_buffer_at("batch_attn_out").to_owned(),
                    };
                    carrier = Some(owned);
                }
                let cb: &metal::CommandBufferRef = carrier.as_ref().unwrap();
                let (lbuf, _low_len) = bridge.encode_attention_low_only(
                    cb, attn_decode, head_dim, n_head, pos, ratio != 0, low_arm,
                    shape.n_out_group * shape.n_lora_o,
                )?;
                lbufs.push(lbuf);
                slot_ctx.push(SlotCtx { residual, split_dev });
            }

            let cb: &metal::CommandBufferRef = carrier.as_ref().unwrap();

            // Blit copy: gather per-slot lbufs into one contiguous stacked buffer.
            let stacked_low = bridge.out_buffer(
                (n_slots * low_dim * 4) as u64, shared,
            );
            let stacked_block = bridge.out_buffer(
                (n_slots * d as usize * 4) as u64, shared,
            );
            let blit = cb.new_blit_command_encoder();
            for (i, lbuf) in lbufs.iter().enumerate() {
                blit.copy_from_buffer(
                    lbuf,
                    0,
                    &stacked_low,
                    (i * low_dim * 4) as u64,
                    (low_dim * 4) as u64,
                );
            }
            blit.end_encoding();

            // Phase 2: batched O_proj — weight read ONCE for all slots.
            bridge.encode_matmul_plain_n(
                cb, bw, bk, low_dim as u32, d, &stacked_low, &stacked_block,
                true, n_slots as u32,
            )?;

            // Phase 3: per-slot HC_expand + mix_norm + router from stacked_block.
            let router_after_in = if !chain_b {
                Some(RouterAfter {
                    gate_inp,
                    kind: gate_kind,
                    n_expert,
                    bias: &exp_bias,
                    n_expert_used: used,
                    expert_weight_scale: EXPERT_WEIGHT_SCALE,
                })
            } else {
                None
            };
            for (i, ctx) in slot_ctx.iter().enumerate() {
                let bbuf_offset = (i * d as usize * 4) as u64;
                let cont = bridge.encode_output_continuation(
                    cb, &stacked_block, bbuf_offset, &ctx.residual, &ctx.split_dev,
                    fw, &hc_ffn_scale, &hc_ffn_base, &ffn_norm_w,
                    d, hc, SINKHORN_ITERS, HC_EPS, eps, router_after_in,
                )?;
                let mix_hc = 2 * hc as usize + (hc * hc) as usize;
                let hc_values = (hc * d) as usize;
                let attn_after = Some(crate::v41_bridge::AttnAfterBuffers::new(
                    lbufs[i].clone(), low_dim,
                    stacked_block.clone(), d as usize,
                    cont.expanded, hc_values,
                    cont.splitbuf, mix_hc,
                    cont.obuf, d as usize,
                ));
                let deferred_sel = cont.router_bufs.map(|b| b.take_selection());
                phase_a_cbs.push(carrier.as_ref().unwrap().to_owned());
                let sel_handle = if chain_b {
                    RouterSelectionHandle::Ready(crate::v41_bridge::RouterSelection {
                        probs: Vec::new(),
                        selected: Vec::new(),
                        weights: Vec::new(),
                        logits: None,
                    })
                } else {
                    deferred_sel.unwrap_or_else(|| RouterSelectionHandle::Ready(
                        crate::v41_bridge::RouterSelection {
                            probs: Vec::new(),
                            selected: Vec::new(),
                            weights: Vec::new(),
                            logits: None,
                        },
                    ))
                };
                phase_a.push(SlotPhaseA {
                    block: Vec::new(),
                    after_attn: Vec::new(),
                    ffn_split: Vec::new(),
                    ffn_norm: Vec::new(),
                    sel_handle,
                    attn_after,
                    sel_was_chained: false,
                    logits_sep: Vec::new(),
                });
            }
        } else if chain_a {
            for (i, (residual, attn_split, window_dev, q_dev, split_dev, proj_cb)) in
                chain_stash.drain(..).enumerate()
            {
                let state: &V41State = &*states[i];
                let attended = n_comp.min(512);
                let n_raw = (pos + 1).min(128);
                let raw_start = (pos + 1 - n_raw) % 128;
                let attn_decode = AttentionDecode {
                    q: &[],
                    q_dev: Some(&q_dev),
                    raw_kv: &[],
                    raw_kv_dev: Some(&window_dev),
                    n_raw,
                    raw_cap: 128,
                    raw_start,
                    comp_kv: &[],
                    sinks: &sinks,
                    n_head,
                    head_dim,
                    round: true,
                    gather: if n_comp != 0 {
                        Some(GatherKv {
                            source: &state.compressed[own],
                            ids: &state.selected_comp[..attended as usize],
                            source_rows: n_comp,
                        })
                    } else {
                        None
                    },
                };
                // The project's open buffer when it left one (it IS the carrier),
                // else the carrier an earlier slot's output chain opened, else
                // none and the output chain opens it.
                let cb_in = proj_cb.or_else(|| carrier.clone());
                let mut heads: Vec<f32> = Vec::new();
                let router_after_in = if !chain_b {
                    Some(RouterAfter {
                        gate_inp,
                        kind: gate_kind,
                        n_expert,
                        bias: &exp_bias,
                        n_expert_used: used,
                        expert_weight_scale: EXPERT_WEIGHT_SCALE,
                    })
                } else {
                    None
                };
                let (low, block, after_attn, ffn_split, ffn_norm, deferred_sel, attn_after, chain_cb) =
                    crate::v41_bridge::with_after_attn_deferred(|| {
                        bridge.attention_output_then_after_attention(
                            &mut heads, head_dim, n_head, pos, il, ratio != 0, low_arm, bw, bk,
                            shape.n_out_group * shape.n_lora_o, d, &residual, &attn_split, fw, fk,
                            &hc_ffn_scale, &hc_ffn_base, &ffn_norm_w, d, hc, SINKHORN_ITERS,
                            HC_EPS, eps, Some(attn_decode), router_after_in, Some(&split_dev), cb_in,
                        )
                    })?;
                let cb = chain_cb.with_context(|| {
                    format!("DS4_V41_BATCH_CHAIN: layer {il} slot {}: the output chain handed no buffer back", slot_of[i])
                })?;
                if attn_after.is_none() {
                    bail!(
                        "DS4_V41_BATCH_CHAIN: layer {il} slot {}: the output chain settled on the host",
                        slot_of[i]
                    );
                }
                tap.see(pos, il, Stage::AttnLow, &low)?;
                tap.see(pos, il, Stage::Block, &block)?;
                tap.see(pos, il, Stage::AfterAttn, &after_attn)?;
                tap.see(pos, il, Stage::FfnSplit, &ffn_split)?;
                tap.see(pos, il, Stage::FfnNorm, &ffn_norm)?;
                phase_a_cbs.push(cb.clone());
                carrier = Some(cb);
                let sel_handle = if chain_b {
                    RouterSelectionHandle::Ready(crate::v41_bridge::RouterSelection {
                        probs: Vec::new(),
                        selected: Vec::new(),
                        weights: Vec::new(),
                        logits: None,
                    })
                } else {
                    deferred_sel.unwrap_or_else(|| RouterSelectionHandle::Ready(
                        crate::v41_bridge::RouterSelection {
                            probs: Vec::new(),
                            selected: Vec::new(),
                            weights: Vec::new(),
                            logits: None,
                        },
                    ))
                };
                phase_a.push(SlotPhaseA {
                    block,
                    after_attn,
                    ffn_split,
                    ffn_norm,
                    sel_handle,
                    attn_after,
                    sel_was_chained: false,
                    logits_sep: Vec::new(),
                });
            }
        }

        if batch_out {
            let heads_v: Vec<Vec<f32>> = out_stash.iter().map(|s| s.0.clone()).collect();
            let res_refs: Vec<&[f32]> = out_stash.iter().map(|s| s.1.as_slice()).collect();
            let split_refs: Vec<&[f32]> = out_stash.iter().map(|s| s.2.as_slice()).collect();
            let dev_refs: Vec<&metal::Buffer> = out_stash.iter().map(|s| &s.3).collect();
            let outs = bridge.attention_output_mix_batch(
                &heads_v, head_dim, n_head, pos, ratio != 0, low_arm, bw, bk,
                shape.n_out_group * shape.n_lora_o, d, &res_refs, &split_refs, &dev_refs, fw,
                &hc_ffn_scale, &hc_ffn_base, &ffn_norm_w, d, hc, SINKHORN_ITERS, HC_EPS, eps,
                gate_inp, gate_kind, n_expert,
            )?;
            for (low, block, after_attn, ffn_split, ffn_norm, logits_sep) in outs {
                tap.see(pos, il, Stage::AttnLow, &low)?;
                tap.see(pos, il, Stage::Block, &block)?;
                tap.see(pos, il, Stage::AfterAttn, &after_attn)?;
                tap.see(pos, il, Stage::FfnSplit, &ffn_split)?;
                tap.see(pos, il, Stage::FfnNorm, &ffn_norm)?;
                // The router selection, exactly as the per-slot arm runs it when
                // the logits were computed on their own (route_chained off).
                let (sel_handle, back) = bridge.router_select(
                    &logits_sep,
                    &exp_bias,
                    used,
                    EXPERT_WEIGHT_SCALE,
                    None,
                    match carrier.as_ref() {
                        Some(c) => carry::Buffers::Passenger(c),
                        None => carry::Buffers::None,
                    },
                )?;
                if let Some(cb) = back {
                    carrier = Some(cb);
                }
                phase_a.push(SlotPhaseA {
                    block,
                    after_attn,
                    ffn_split,
                    ffn_norm,
                    sel_handle,
                    attn_after: None,
                    sel_was_chained: false,
                    logits_sep,
                });
            }
        }

        // ONE wait for the whole layer, on the last buffer committed. The queue
        // is serial, so its completion implies every earlier slot's. This is the
        // N waits -> 1 that the split exists for, and it is still a wait at the
        // SAME layer boundary: nothing is left in flight across a layer, which
        // is what keeps the readbacks below legal.
        //
        // Accounting caveat, stated because it is a real consequence and not a
        // free win: `wait_and_charge_gpu` charges ONE buffer's GPU window and
        // consumes the single `cb_opened` encode stamp, which belongs to the
        // last buffer opened -- which, on a layer that shares its carrier, is
        // the first slot's. So the charge covers the layer's whole window but
        // is attributed to one site and one slot; `by_site_ns` for the layer is
        // not a per-slot breakdown.
        // The one commit for the layer: on the carrier the last slot handed
        // back, never on a stale handle the caller kept. Every slot's uploads
        // went into this buffer after the previous slot's encoding, and the
        // single `wait_and_charge_gpu` below is what clears the upload cursor
        // for all of them.
        // DS4_V41_CHAIN_B_DEVICE_IN (default ON since round 44; =0 opts out): when every slot's phase A rode in the
        // one open carrier and left its output chain on the device, the batched chain B
        // (router, routed MoE, wide shared expert, tail) is encoded into that SAME
        // buffer from the device buffers, and the layer pays one commit + wait instead
        // of two. Phase B below then finds its results already in hand.
        let mut chain_b_pre: Option<Vec<(crate::v41_bridge::RouterSelection, RoutedMoe)>> = None;
        let device_in = chain_b
            && n_tokens > 1
            && std::env::var("DS4_V41_CHAIN_B_DEVICE_IN").as_deref() != Ok("0")
            && std::env::var("DS4_V41_CHAIN_B_SHEXP_N").as_deref() == Ok("1")
            && std::env::var("DS4_V41_Q5K_TOK").as_deref() != Ok("1")
            && carrier.is_some()
            && phase_a.len() == n_tokens
            && phase_a.iter().all(|pa| pa.attn_after.is_some())
            && phase_a_cbs.iter().all(|c| {
                std::ptr::eq::<metal::CommandBufferRef>(&**c, &**carrier.as_ref().unwrap())
            });
        if device_in {
            let cb = carrier.take().unwrap();
            let slots_dev: Vec<&crate::v41_bridge::AttnAfterBuffers> =
                phase_a.iter().map(|pa| pa.attn_after.as_ref().unwrap()).collect();
            let t0 = MoeTail {
                shexp: SharedExpertWeights {
                    gate: gw,
                    gate_kind: gk,
                    up: uw,
                    up_kind: uk,
                    down: dw,
                    down_kind: dk,
                },
                after_attn: &[],
                ffn_split: &[],
                n_hc: hc,
                n_ff: ff,
                shexp_clamp: SWIGLU_CLAMP_EXP,
            };
            let pending = bridge.router_then_routed_moe_n_wide_dev(
                &cb, &slots_dev, t0, gate_inp, gate_kind, n_expert, &exp_bias, used,
                EXPERT_WEIGHT_SCALE, quant, span_gate, span_up, span_down, il, ff, d,
                SWIGLU_CLAMP_EXP,
            )?;
            cb.commit();
            bridge.wait_and_charge_gpu(&cb);
            if cb.status() == metal::MTLCommandBufferStatus::Error {
                bail!("the device-fed phase A + chain B buffer failed (layer {il})");
            }
            bridge.wait_deferred();
            chain_b_pre = Some(bridge.wide_dev_read(pending));
        } else if let Some(cb) = carrier.take() {
            cb.commit();
            bridge.wait_and_charge_gpu(&cb);
        }
        debug_assert_eq!(phase_a_cbs.len(), phase_a.len());
        // Now every slot's buffer has completed, so every status and every
        // readback is meaningful. Check the statuses first: a failed buffer
        // would make the readbacks below read garbage that looks like data.
        for (i, cb) in phase_a_cbs.iter().enumerate() {
            if cb.status() == metal::MTLCommandBufferStatus::Error {
                bail!(
                    "the chained project + attention + router buffer failed \
                     (slot {}, layer {il})",
                    slot_of[i]
                );
            }
        }

        // PHASE B, PASS 1: resolve every slot's one-shot handles into host
        // vectors. This pass exists ONLY so the shared expert can run once for
        // the whole layer: `ffn_norm` for a slot does not exist until that
        // slot's `attn_after` handle has been read, the read consumes the handle
        // by value, and `phase_a` is drained by this loop -- so a single pass
        // cannot both produce all N norms and then use them jointly.
        //
        // Splitting is behaviour-preserving: nothing here touches the GPU, and
        // each slot's own vectors are the ones the one-pass version would have
        // had at the same point.
        struct SlotPhaseB {
            block: Vec<f32>,
            after_attn: Vec<f32>,
            ffn_split: Vec<f32>,
            ffn_norm: Vec<f32>,
            sel: crate::v41_bridge::RouterSelection,
            sel_was_chained: bool,
            logits_sep: Vec<f32>,
        }
        let mut slots_b: Vec<SlotPhaseB> = Vec::with_capacity(n_tokens);
        for (i, pa) in phase_a.into_iter().enumerate() {
            let slot = slot_of[i];
            let mut after_attn = pa.after_attn;
            let mut ffn_split = pa.ffn_split;
            let mut ffn_norm = pa.ffn_norm;
            let mut attn_after = pa.attn_after;
            let sel_handle = pa.sel_handle;

            // Reading the handle is required on BOTH arms: the settled arm
            // returns the five vectors EMPTY and hands the handle back, so
            // reading it only in the chained arm is what fed an empty
            // `ffn_norm` to the shared expert ("shared expert: 0 inputs").
            if let Some(attn_after_h) = attn_after.as_ref() {
                let (low, bl, aa, fs, fnm) = attn_after_h.read();
                after_attn = aa;
                ffn_split = fs;
                ffn_norm = fnm;
                let _ = bl;
                if std::env::var("DS4_V41_SEL_DEBUG").is_ok() {
                    eprintln!(
                        "ds4-attndebug: pos={pos} layer={il} slot={slot} low={} block={} after={} split={} norm={}",
                        low.len(), pa.block.len(), after_attn.len(), ffn_split.len(), ffn_norm.len()
                    );
                }
                attn_after = None;
            }
            let sel = sel_handle.resolve_counted(bridge);
            if std::env::var("DS4_V41_SEL_DEBUG").is_ok() {
                eprintln!(
                    "ds4-seldebug: pos={pos} layer={il} slot={slot} chained={} selected={:?} weights={:?} route_chained={route_chained}",
                    pa.sel_was_chained, sel.selected, sel.weights,
                );
            }
            // `tail_ok` follows from `need_host` and the phase gates, so it is a
            // function of `(il, pos)` alone and cannot legitimately differ
            // between slots at one position. It is checked here, once per slot,
            // exactly where the one-pass version checked it.
            let tail_ok = attn_after.is_none() && !after_attn.is_empty() && !ffn_split.is_empty();
            if !tail_ok && attn_after.is_some() && !chain_a {
                bail!(
                    "decode_step_batch: layer {il}, position {pos}: the attention did not \
                     settle on the host (attn_after handle present, after_attn {} floats, \
                     ffn_split {} floats) -- the batch body has no host vectors to fold, \
                     so it cannot apply this layer's tail for any slot",
                    after_attn.len(),
                    ffn_split.len()
                );
            }
            slots_b.push(SlotPhaseB {
                block: pa.block,
                after_attn,
                ffn_split,
                ffn_norm,
                sel,
                sel_was_chained: pa.sel_was_chained,
                logits_sep: pa.logits_sep,
            });
        }

        // THE SHARED EXPERT, ONCE FOR THE LAYER.
        //
        // This is 160 of the four-slot batched walk's remaining extra command
        // buffers -- four `shexp` submissions a layer where four serial steps pay
        // none. `shared_expert_n` takes all N norms at once and needs the gate,
        // up and down matvecs on a K-quant arm (the arms with a token axis); on
        // anything else it REFUSES rather than computing token 0 N times, which
        // is why it is only used when the types allow it.
        //
        // The norms are stacked contiguously in slot order, which is what the
        // per-token strides require.
// DS4_V41_BATCH_CHAIN: the router, routed MoE and tail of every slot in ONE
        // submission. Consumes `slots_b`, so the shared-expert batch and the
        // per-slot loop below see no slots and `pending_tail` stays empty.
        if chain_b && !slots_b.is_empty() {
            let shexp = SharedExpertWeights {
                gate: gw,
                gate_kind: gk,
                up: uw,
                up_kind: uk,
                down: dw,
                down_kind: dk,
            };
            let inputs: Vec<(&[f32], Option<MoeTail<'_>>)> = slots_b
                .iter()
                .map(|sb| {
                    (
                        sb.ffn_norm.as_slice(),
                        Some(MoeTail {
                            shexp,
                            after_attn: &sb.after_attn,
                            ffn_split: &sb.ffn_split,
                            n_hc: hc,
                            n_ff: ff,
                            shexp_clamp: SWIGLU_CLAMP_EXP,
                        }),
                    )
                })
                .collect();
            let outs = match chain_b_pre.take() {
                Some(o) => o,
                None => bridge.router_then_routed_moe_n(
                    inputs, gate_inp, gate_kind, n_expert, &exp_bias, used, EXPERT_WEIGHT_SCALE, quant,
                    span_gate, span_up, span_down, il, ff, d, SWIGLU_CLAMP_EXP,
                )?,
            };
            for (i, (sb, (sel, routed))) in slots_b.iter().zip(outs).enumerate() {
                let slot = slot_of[i];
                if std::env::var("DS4_V41_SEL_DEBUG").is_ok() {
                    eprintln!(
                        "ds4-seldebug: pos={pos} layer={il} slot={slot} batch_chain selected={:?} weights={:?}",
                        sel.selected, sel.weights,
                    );
                }
                tap.see(pos, il, Stage::RouteLogits, sel.logits.as_deref().unwrap_or(&[]))?;
                if let Ok(path) = std::env::var("DS4_V41_DUMP_ROUTE") {
                    use std::io::Write;
                    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&path) {
                        let ids: Vec<String> = sel.selected.iter().map(|e| e.to_string()).collect();
                        let _ = writeln!(f, "{pos},{il},{slot},{}", ids.join(","));
                    }
                }
                let shared = routed.shared.clone().unwrap_or_default();
                tap.see(pos, il, Stage::MoeShared, &shared)?;
                tap.see(pos, il, Stage::MoeRouted, &routed.out)?;
                let (moe_block, next_residual) = routed.tail.clone().with_context(|| {
                    format!("DS4_V41_BATCH_CHAIN: layer {il} slot {slot}: the chained MoE tail came back empty")
                })?;
                tap.see(pos, il, Stage::MoeBlock, &moe_block)?;
                residuals[i] = next_residual;
                *pres[i] = sb.ffn_split[..hc as usize].to_vec();
                tap.see(pos, il, Stage::Residual, &residuals[i])?;
                reports[i].fused_attn_output = fused_attn_output;
            }
            slots_b.clear();
        }
        let shared_wide: Option<Vec<f32>> = if slots_b.len() > 1 {
            let mut stacked: Vec<f32> = Vec::with_capacity(slots_b.len() * d as usize);
            for s in slots_b.iter() {
                stacked.extend_from_slice(&s.ffn_norm);
            }
            match bridge.shared_expert_n(
                gw, gk, uw, uk, dw, dk, &stacked, d, ff, SWIGLU_CLAMP_EXP,
                slots_b.len() as u32,
            ) {
                Ok(v) => Some(v),
                Err(_) => None,
            }
        } else {
            None
        };

        // PHASE B, PASS 2: the router selection, the routed MoE, and the tail.
        //
        // MERGE_MOE_CB: encode all slots' routed MoE into one CB per layer.
        let merged_moe: Option<Vec<RoutedMoe>> = if merge_moe_cb && !slots_b.is_empty() {
            use crate::v41_bridge::MergedMoeSlot;
            let mut routes: Vec<Vec<i32>> = Vec::with_capacity(slots_b.len());
            for sb in slots_b.iter() {
                let route: Vec<i32> = if std::env::var("DS4_V41_PIN_ROUTE").as_deref() == Ok("1") {
                    (0..sb.sel.selected.len() as i32).collect()
                } else {
                    sb.sel.selected.clone()
                };
                routes.push(route);
            }
            let moe_slots: Vec<MergedMoeSlot<'_>> = slots_b.iter().enumerate()
                .map(|(k, sb)| MergedMoeSlot {
                    selected: &routes[k],
                    x: &sb.ffn_norm,
                    route_weights: &sb.sel.weights,
                })
                .collect();
            Some(bridge.routed_moe_ids_merged(
                quant, span_gate, span_up, span_down, &moe_slots, il, ff, d, n_expert,
                SWIGLU_CLAMP_EXP,
            )?)
        } else {
            None
        };

        for (i, sb) in slots_b.into_iter().enumerate() {
            let slot = slot_of[i];
            let mut report = reports[i];
            let block = sb.block;
            let after_attn = sb.after_attn;
            let ffn_split = sb.ffn_split;
            let ffn_norm = sb.ffn_norm;
            let sel_was_chained = sb.sel_was_chained;
            let logits_sep = sb.logits_sep;
            let sel = sb.sel;

            let logits = sel.logits.clone().unwrap_or(logits_sep);
            tap.see(pos, il, Stage::RouteLogits, &logits)?;

            if let Ok(path) = std::env::var("DS4_V41_DUMP_ROUTE") {
                use std::io::Write;
                if let Ok(mut f) = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&path)
                {
                    let ids: Vec<String> = sel.selected.iter().map(|e| e.to_string()).collect();
                    let _ = writeln!(f, "{pos},{il},{slot},{}", ids.join(","));
                }
            }
            let _ = &block;
            let shared_sep = match shared_wide.as_ref() {
                Some(v) => {
                    let off = i * d as usize;
                    v[off..off + d as usize].to_vec()
                }
                None => bridge
                    .shared_expert(gw, gk, uw, uk, dw, dk, &ffn_norm, d, ff, SWIGLU_CLAMP_EXP)?,
            };

            let routed: RoutedMoe = if let Some(ref m) = merged_moe {
                m[i].clone()
            } else if cpu_moe {
                eprintln!(
                    "ds4-server: V4.1 layer {il}: CPU routed-MoE fallback for IQ1_M \
                     (slow correctness bridge, not a serving path)"
                );
                let route: Vec<i32> = if std::env::var("DS4_V41_PIN_ROUTE").as_deref() == Ok("1") {
                    (0..sel.selected.len() as i32).collect()
                } else {
                    sel.selected.clone()
                };
                cpu_routed_moe(src, il, &route, &sel.weights, &ffn_norm, ff, d, SWIGLU_CLAMP_EXP)?
            } else {
                let route: Vec<i32> = if std::env::var("DS4_V41_PIN_ROUTE").as_deref() == Ok("1") {
                    (0..sel.selected.len() as i32).collect()
                } else {
                    sel.selected.clone()
                };
                bridge.routed_moe_ids(
                    quant, span_gate, span_up, span_down, &route, il, &ffn_norm,
                    &sel.weights, ff, d, n_expert, SWIGLU_CLAMP_EXP, None,
                )?
            };
            let shared = routed.shared.clone().unwrap_or(shared_sep);
            tap.see(pos, il, Stage::MoeShared, &shared)?;
            tap.see(pos, il, Stage::MoeRouted, &routed.out)?;
            match routed.tail.clone() {
                // The chained arm already produced both outputs on device.
                Some(t) => {
                    let (moe_block, next_residual) = t;
                    tap.see(pos, il, Stage::MoeBlock, &moe_block)?;
                    residuals[i] = next_residual;
                    *pres[i] = ffn_split[..hc as usize].to_vec();
                    tap.see(pos, il, Stage::Residual, &residuals[i])?;
                }
                // The tail is DEFERRED: collect this slot's inputs and fold all N
                // in one submission after the loop. See `pending_tail`.
                None => {
                    let block: Vec<f32> =
                        routed.out.iter().zip(&shared).map(|(a, b)| a + b).collect();
                    pending_tail.push((i, block, after_attn, ffn_split));
                }
            }
            report.fused_attn_output = fused_attn_output;
            reports[i] = report;
        }

        // THE MoE TAIL FOR THE WHOLE LAYER, IN ONE SUBMISSION.
        //
        // This used to be one `round_then_expand` per slot inside the loop
        // above, which is four command buffers a layer where four serial steps
        // pay none -- measured as the whole of the batched walk's +320 buffers
        // (`shexp` and `moe_tail` at 0 -> 160 each, 160 = 4 slots x 40 layers).
        // `round_then_expand_n` takes all four rows at once, so it is one.
        //
        // The rows are stacked CONTIGUOUSLY in slot order: `block` is
        // `N * d`, `after_attn` is `N * hc * d`, and `ffn_split` is `N * mix_hc`.
        // That is what the kernel's per-token strides require, and it is why the
        // stacking is done here rather than left to the caller of the tail.
        if !pending_tail.is_empty() {
            let n_pending = pending_tail.len();
            let d_us = d as usize;
            let mix = (2 * hc + hc * hc) as usize;
            let mut slab_block: Vec<f32> = Vec::with_capacity(n_pending * d_us);
            let mut slab_attn: Vec<f32> = Vec::with_capacity(n_pending * hc as usize * d_us);
            let mut slab_split: Vec<f32> = Vec::with_capacity(n_pending * mix);
            for (_, b, a, s) in pending_tail.iter() {
                slab_block.extend_from_slice(b);
                slab_attn.extend_from_slice(a);
                slab_split.extend_from_slice(s);
            }
            let host_tail = std::env::var("DS4_V41_HOST_MOE_TAIL").as_deref() == Ok("1");
            let (out_blocks, out_resid) = if host_tail {
                round_then_expand_n_host(
                    &slab_block,
                    &slab_attn,
                    &slab_split,
                    d,
                    hc,
                    n_pending as u32,
                )
            } else {
                bridge.round_then_expand_n(
                    &slab_block,
                    &slab_attn,
                    &slab_split,
                    d,
                    hc,
                    n_pending as u32,
                )?
            };
            // Fan the stacked outputs back out in slot order, and tap each slot
            // at the same stages and in the same order the per-slot code did.
            for (k, (i, _, _, ffn_split)) in pending_tail.iter().enumerate() {
                let blk = &out_blocks[k * d_us..(k + 1) * d_us];
                tap.see(pos, il, Stage::MoeBlock, blk)?;
                residuals[*i] = out_resid[k * hc as usize * d_us..(k + 1) * hc as usize * d_us]
                    .to_vec();
                *pres[*i] = ffn_split[..hc as usize].to_vec();
                tap.see(pos, il, Stage::Residual, &residuals[*i])?;
            }
        }
    }

    // ds41_graph_logits, once per slot.
    let (hw, hk) = w.plain("output.weight")?;
    let output_norm_w = w.f32v("output_norm.weight")?;
    let mut outs: Vec<Vec<f32>> = Vec::with_capacity(n_tokens);
    for i in 0..n_tokens {
        let normed =
            bridge.hc_sum_then_norm(&residuals[i], pres[i], &output_norm_w, d, hc, eps, false)?;
        let (hwo, hko) = (hw, hk);
        // `ds41_output_projection` passes round = false: no BF16 on the head.
        let out = bridge.matmul_plain(hwo, hko, d, shape.n_vocab, &normed)?;
        if out.len() as u32 != shape.n_vocab {
            bail!(
                "the head produced {} logits, not {}",
                out.len(),
                shape.n_vocab
            );
        }
        tap.see(pos, N_LAYER, Stage::Logits, &out)?;
        outs.push(out);
    }
    if std::env::var("DS4_V41_COST").as_deref() == Ok("1") {
        eprintln!(
            "ds4-cost-batch: slots={n_tokens} batch_chain_a_layers={chained_a_layers} batch_chain_b_layers={chained_b_layers}"
        );
    }
    print_cost(bridge);
    {
        use std::sync::atomic::Ordering::Relaxed;
        let c = bridge.cost();
        let n = BATCH_N.fetch_add(n_tokens as u64, Relaxed) + n_tokens as u64;
        BATCH_CALLS.fetch_add(1, Relaxed);
        BATCH_WALL_NS.fetch_add(batch_t0.elapsed().as_nanos() as u64, Relaxed);
        BATCH_GPU_NS.fetch_add(c.gpu_ns, Relaxed);
        BATCH_CBS.fetch_add(c.command_buffers as u64, Relaxed);
        BATCH_HOST_CHARGES.fetch_add(c.host_charges as u64, Relaxed);
        if due(BATCH_CALLS.load(Relaxed)) {
            let calls = BATCH_CALLS.load(Relaxed).max(1);
            let wall = BATCH_WALL_NS.load(Relaxed).max(1);
            let gpu = BATCH_GPU_NS.load(Relaxed);
            eprintln!(
                "ds4_metal: steps {n} via decode_step_batch ({} calls, {:.2} tok/call) | \
                 {:.1} ms/call wall, {:.1} ms/call GPU-busy ({:.1}% of call wall) | \
                 {:.1} cbs/call, {:.1} host charges/call",
                calls,
                n as f64 / calls as f64,
                wall as f64 / 1e6 / calls as f64,
                gpu as f64 / 1e6 / calls as f64,
                100.0 * gpu as f64 / wall as f64,
                BATCH_CBS.load(Relaxed) as f64 / calls as f64,
                BATCH_HOST_CHARGES.load(Relaxed) as f64 / calls as f64,
            );
        }
    }
    Ok((outs, reports))
}

/// Little-endian primitives for the on-disk prefill snapshot.
pub(crate) mod snap_io {
    use std::io::{Read, Result, Write};

    pub fn put_u64(w: &mut dyn Write, v: u64) -> Result<()> {
        w.write_all(&v.to_le_bytes())
    }

    pub fn get_u64(r: &mut dyn Read) -> Result<u64> {
        let mut b = [0u8; 8];
        r.read_exact(&mut b)?;
        Ok(u64::from_le_bytes(b))
    }

    pub fn put_f32s(w: &mut dyn Write, v: &[f32]) -> Result<()> {
        put_u64(w, v.len() as u64)?;
        let mut buf = Vec::with_capacity(v.len() * 4);
        for x in v {
            buf.extend_from_slice(&x.to_le_bytes());
        }
        w.write_all(&buf)
    }

    pub fn get_f32s(r: &mut dyn Read) -> Result<Vec<f32>> {
        let n = get_u64(r)? as usize;
        if n > (1usize << 34) {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "prefill snapshot: implausible length"));
        }
        let mut buf = vec![0u8; n * 4];
        r.read_exact(&mut buf)?;
        Ok(buf.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }
}

/// One step's DS4_V41_COST lines (per-site wall, GPU and dispatch counts),
/// shared by the single-token and the batched walk.
fn print_cost(bridge: &V41Bridge) {
    if std::env::var("DS4_V41_COST").as_deref() != Ok("1") {
        return;
    }
    let c = bridge.cost();
    let mut rows: Vec<(&str, u64, u64, u64, u64, u64)> = (0..c.by_site.len())
        .filter(|&i| c.by_site[i].1 > 0 || c.by_site_ns[i] > 0)
        .map(|i| (c.by_site[i].0, c.by_site[i].1, c.by_site_ns[i], c.by_site_gpu_ns[i], c.by_site_dispatch[i], c.by_site_bytes[i]))
        .collect();
    rows.sort_by(|a, b| b.2.cmp(&a.2));
    let (spans, taken, declined) = bridge.pread_stats();
    eprintln!(
        "ds4-cost-pread: spans={spans} taken={taken} declined={declined}"
    );
    eprintln!(
        "ds4-cost: cbs={} host_charges={} gpu_ms={:.1} out_alloc={} recycled={} pool_keys={} pool_bufs={} pool_mib={:.1} expert_hits={} misses={}",
        c.command_buffers, c.host_charges, c.gpu_ns as f64 / 1e6,
        c.out_alloc_bytes, c.out_recycled, c.out_pool_keys, c.out_pool_buffers,
        c.out_pool_bytes as f64 / (1024.0 * 1024.0), c.expert_hits, c.expert_misses
    );
    eprintln!(
        "ds4-cost-host: encode_ms={:.2} upload_ms={:.2} uploads={} up_bytes={} readback_ms={:.2} readbacks={} read_bytes={} alloc_ms={:.2} allocs={} recycled={} drain_ms={:.2}",
        c.encode_ns as f64 / 1e6, c.upload_ns as f64 / 1e6, c.uploads, c.bytes_up,
        c.readback_ns as f64 / 1e6, c.readbacks, c.readback_bytes,
        c.out_alloc_ns as f64 / 1e6, c.out_allocs, c.out_recycled, c.drain_ns as f64 / 1e6,
    );
    for (len, site, n, ns) in crate::v41_bridge::take_upload_hist().into_iter().take(12) {
        eprintln!("ds4-upload-hist: len={len} site={site} n={n} mib={:.1} ms={:.2}", (len * n) as f64 / 1048576.0, ns as f64 / 1e6);
    }
    for (name, n, ns, gpu, disp, wbytes) in rows {
        eprintln!(
            "ds4-cost-site: {name} n={n} ms={:.2} gpu_ms={:.2} disp={disp} wmib={:.1} wgbps={:.1}",
            ns as f64 / 1e6,
            gpu as f64 / 1e6,
            wbytes as f64 / 1048576.0,
            if gpu > 0 { wbytes as f64 / gpu as f64 } else { 0.0 },
        );
    }
}

fn bf16_round_host(x: &mut [f32]) {
    for v in x.iter_mut() {
        let bits = v.to_bits();
        let rounded = if (bits & 0x7f80_0000) != 0x7f80_0000 {
            (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF_0000
        } else {
            bits & 0xFFFF_0000
        };
        *v = f32::from_bits(rounded);
    }
}

fn round_then_expand_n_host(
    block: &[f32],
    residual_hc: &[f32],
    split: &[f32],
    n_embd: u32,
    n_hc: u32,
    n_tokens: u32,
) -> (Vec<f32>, Vec<f32>) {
    let d = n_embd as usize;
    let hc = n_hc as usize;
    let n = n_tokens as usize;
    let mix_hc = 2 * hc + hc * hc;

    let mut rounded = block.to_vec();
    bf16_round_host(&mut rounded);

    let mut output = vec![0.0f32; d * hc * n];
    for t in 0..n {
        let post_base = t * mix_hc + hc;
        let comb_base = t * mix_hc + 2 * hc;
        for dd in 0..d {
            let block_v = rounded[t * d + dd];
            let r0 = residual_hc[dd + 0 * d + t * hc * d];
            let r1 = residual_hc[dd + 1 * d + t * hc * d];
            let r2 = residual_hc[dd + 2 * d + t * hc * d];
            let r3 = residual_hc[dd + 3 * d + t * hc * d];
            for dst_hc in 0..hc {
                let acc = block_v * split[post_base + dst_hc]
                    + split[comb_base + dst_hc + 0 * hc] * r0
                    + split[comb_base + dst_hc + 1 * hc] * r1
                    + split[comb_base + dst_hc + 2 * hc] * r2
                    + split[comb_base + dst_hc + 3 * hc] * r3;
                output[dd + dst_hc * d + t * hc * d] = acc;
            }
        }
    }
    bf16_round_host(&mut output);

    (rounded, output)
}
