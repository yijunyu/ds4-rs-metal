# The port, in the order the measurements allow it

Written 2026-12-10, after round 1 fixed the baseline at **0.000 tok/s** against a **6.49** target.
This is a plan of milestones, not of code volume: each one names the measurement that proves it and
the KPI movement it predicts, so a round that does not move the KPI is visible as such.

## What the engine is, and what is already reusable

- The served path is `ds4-server` → `AnyRunner` (`crates/ds4_server/src/backend.rs:104`), which
  dispatches on `general.architecture`. There is no `inkling2` arm; round 1 measured the fallthrough
  (`mmap` of the model DIRECTORY by the DeepSeek layout validator, exit 1, no token).
- The streaming machinery the campaign depends on is the expert cache in
  `crates/ds4_metal/src/macos.rs` (`DS4_SSD_CACHE_GB`), which is what held a model larger than
  memory on this host before. It is not tied to `deepseek41`, but the runner that drives it is.
- `Vocab::from_gguf` already exists and is used by the qwen/laguna paths, so the tokenizer is not a
  port item.
- The instrument is frozen: `flashrsi/inkling2-stream/kpi_decode_tps.py` runs the same 1019-token,
  128-token, three-run protocol that measured 6.492 for the retired model.

## The model, from its own header

| | |
|---|---|
| architecture | `inkling2` (GGUF v3, 73 KV pairs, five shards, 190,584,243,104 B) |
| layers | 48 (`inkling2.block_count`) |
| context | 1,048,576 (`inkling2.context_length`); the frozen protocol asks for 262,144 |
| experts | 384 routed, 8 used per token; `ffn_down_exps` and a **fused** `ffn_gate_up_exps` per block, so two expert tensors per layer, not three |
| expert bytes per token | ~3.85 GB (measured per-block dtype mix, not 3.66) |
| attention | sliding window 1024 on 40 of 48 layers, 8 global; every layer also carries a relative attention of the same 1024 extent (the closing answer for the retired campaign measured that the two mechanisms share the extent) |

## Milestones

### M1 — the loader opens the set (KPI stays 0)

- Resolve a shard **directory** to its five files (the current DeepSeek fallback cannot: it attempts
  to `mmap` the directory itself).
- Parse `inkling2.*` into a shape struct and build the vocabulary from `tokenizer.ggml.*`.
- Add the `inkling2` arm in `AnyRunner::open`, opening the loader and stopping before decode.
- **Proof**: a probe that prints layer count, expert count, vocab size and the shard byte total for
  this model, and refuses a partial set. **Prediction**: KPI flat at 0.000 — this milestone is
  instrument construction, and it is recorded as such.

**Landed in round 2** (record: `sim.json`, prediction: `predictions/round2.md`). The probe reads
`48 layers, 384 experts (8 used/token), 40 sliding-window / 8 global, vocab 200058/201024, 5 shards
190,584,243,104 B, 1092 tensors` and exits 0; a one-shard directory is refused. Two facts were found
by running it, not by reading: the GGUF split keys are typed `u16`, and
`blk.N.attn_res_query.weight` is `[4608, 3]` on global layers against `[4608]` on sliding ones with
no metadata key declaring the 3 — the loader pins the observed value and M2 must identify the three
streams. KPI stayed **0.000**.

### M2 — one greedy token (KPI above 0)

- The smallest graph that emits a valid token id: embedding → one block → final norm → lm head, then
  the full stack, with the KV cache and the windowed attention.
- **Prediction band**: 0.001-0.05 tok/s. Anything above 0 is the milestone; the band is written
  first so a number inside it is not read as a tuning result.

**Landed in round 3 as a CPU reference, not a served path** (record: `sim.json`, prediction:
`predictions/round3.md`). `crates/ds4_metal/src/inkling2_forward.rs` runs the full 48-layer graph in
f32 on the CPU and `inkling2_probe --forward --tokens …` prints its argmax. Against llama.cpp
225a5345bbb0 (CPU backend, `--save-logits`) the single token 32269 gives the same argmax (11), cosine
**0.999980** and top-50 **50/50**; the five-token prompt 32269,11,150084,150231,149884 gives argmax
220, cosine **0.999813** and top-50 **49/50**. The first build of the graph did **not** match (token
151945, cosine 0.112674, top-50 5/50): the layer loop wrote its output with `let mut cur = …`, which
shadowed the carried residual stream, so every layer read the embedding and the final mix read the
embedding too. The falsifier caught it before the round was recorded; the fix is a plain assignment
to the carried `cur`. The KPI stayed **0.000** because the forward is not the served path, so the
band above is still untested and still belongs to the served graph. The reference also carries no
recurrent state and refuses a prompt longer than the 1024-token window; the served graph must carry
the KV and convolution state that this oracle does not.

**Round 4 added the state** (record: `sim.json`, prediction: `predictions/round4.md`):
`InklingSession` carries the per-layer K/V cache, the four convolution histories (K, V, the
attention output and the MoE output, three tokens deep) and the current token's block snapshots.
The five-token prefill is **bit-identical** (`cmp`) to the full-pass forward, and decoding the sixth
token is **bit-identical** to the full pass on the six-token prefix; the five-token logits still
match llama.cpp (argmax 220, cosine 0.999813, top-50 49/50). Each step reads 5,839,342,848 B and
takes 5.24-5.41 s, so the reference now decodes one token at a time. The KPI is still **0.000**
because the session is not served.

### M3 — served decode with the expert cache (KPI 0.1-1)

- Route 8 of 384 experts, stream the missing ones through the existing cache, and keep the served
  profile line (`step(engine)`) intact so the reader stays the same instrument.
- **Prediction band**: 0.1-1.0 tok/s, with the lower bound set by the measured 3.85 GB/token and the
  cache's hit rate on this drive.

**The cache is priced (round 5)** (record: `sim.json`, prediction: `predictions/round5.md`): over 69
positions (5 prefill + 64 decode) the per-layer router selects 8 of 384; the distinct set per layer
is 61-223 (median 122). A per-layer LRU hits 38.4% at 8 slots, 50.7% at 16, 61.7% at 32, 71.8% at
64, **75.8% at 96** and 76.9% at 128. At zero hits one token reads **3,848,601,600 B** of experts;
at 96 slots the implied read is **0.93 GB/token**, at 32 slots 1.47 GB. M3's band therefore starts
from 0.93 GB of expert reads plus the dense weights, not from 3.85 GB.

**Dense residency (round 6)** (record: `sim.json`, prediction: `predictions/round6.md`): the session
keeps the dequantised dense weights, the norms/clips, the router and the LM head; a steady step
reads **3,848,604,192 B** (the experts plus the 2,592 B embedding row) instead of **9,166,892,832 B**,
a 58% cut, with bit-identical logits. Warm steady steps fell to 3.87-4.25 s from 5.24-5.41 s. The
same round corrected the byte counter: rounds 4/5 had charged zero expert bytes (integer division)
and one expert instead of eight, and had charged the whole embedding matrix per token; round 4's
byte witness is therefore recorded unrealised.

**The expert cache, measured (round 7)** (record: `sim.json`, prediction: `predictions/round7.md`):
an 8-slot per-layer f32 LRU (48.9 GB) cuts the last-eight-of-sixteen expert read to
**2,754,054,432 B/step** (28.4% fewer than 3,848,604,192 B), bit-identically. But those steps
averaged **9.46 s**: the 49 GB cache displaces the OS page cache, so the remaining misses are disk
reads; the 5+1 run's 2.72-3.34 s and the recheck's 3.18-6.53 s do not beat the cache-0 control's
3.96-4.15 s. The byte lever is real on the logical read; the time lever is not demonstrated with
f32 residency on this host. A GPU cache would not have this page-cache interaction.

**At the protocol length (round 8)** (record: `sim.json`, prediction: `predictions/round8.md`):
over 133 positions (5 prefill + 128 decodes) the 8-slot rate is 36.4%, 32-slot 62.0%, **96-slot
81.2%**, 128-slot 83.8%; the implied expert read at 96 slots is **0.72 GB/token** (the 69-position
sample said 0.93), and the distinct set per layer is 78-250 (median 146). The M3 band's cache input
is the 96-slot 0.72 GB/token at the protocol's generated length.

**The CPU prefill's floor (round 9)** (record: `sim.json`, prediction: `predictions/round9.md`):
the full-pass 32-token prefill read **139,007,805,696 B in 131.3 s** (1.059 GB/s). The 1019-token
protocol's logical expert read is **3.93 TB**: **1.03 h** at that rate and **4.47 h** at the
single-stream drive. Neither fits a served request, so the CPU session cannot be the served route;
the Metal port is the only one. The round's byte witness was falsified (139.0 GB against the
predicted 126-133) by a **10.53 GB per-token non-expert charge** the prefill budget missed.

**The first Metal kernel (round 10)** (record: `sim.json`, prediction: `predictions/round10.md`):
the IQ2_XXS 66-byte block dequantisation is now a Metal kernel - one thread per output element,
the 256-entry grid and 128-entry signs as constant buffers, the f16 scale built from its bits. On
layer 0's first gate/up expert (82,944 blocks, 21,233,664 values) it matches the CPU
`dequant_iq2_xxs` **bit-for-bit** (max |diff| 0.000e0), 0.078 s on the CPU against 0.007 s for the
GPU dispatch. The IQ2_S type, the matvec and the SITU pair are not ported yet.

**The fused matvec (round 11)** (record: `sim.json`, prediction: `predictions/round11.md`):
the IQ2_XXS gate/up matvec now dequantises each row's 18 blocks in place and accumulates the dot
with one thread per row. On layer 0 expert 0 (4,608 x 4,608) it matches the CPU oracle at
**max |diff| 1.371e-6, cosine 1.000000000**: 0.042 s on the CPU against 0.003 s for the GPU
dispatch. The SITU gate/up activation, the router, the down projection and the served graph are
not fused yet.

**The expert FFN, and the type census (round 12)** (record: `sim.json`, prediction:
`predictions/round12.md`): the layer-0 down tensor is **IQ3_XXS**, not IQ2_XXS (the gate/up is
IQ2_XXS). The first attempt refused on the type; the round added the IQ3_XXS matvec and the full
per-expert FFN - gate/up matvec, SITU (betas 4 and 25), down matvec - then matched the CPU oracle at
**max |diff| 1.907e-6, cosine 1.000000000**: 0.096 s for the CPU oracle against 0.004 s for the
three GPU dispatches. The global layers are not distinguished by expert type: their gate/up is
IQ2_XXS like the sliding layers', and layers 40-47 carry IQ4_XS down tensors (round 14's census).

**The routed MoE (round 13)** (record: `sim.json`, prediction: `predictions/round13.md`):
the F32 router matvec, the sigmoid/top-8/weights (CPU-side from the router logits), the eight
selected experts' FFNs and the weighted sum. On layer 0, one token: the router logits match at
**6.557e-7**, the MoE output at **4.411e-6, cosine 1.000000000**; the GPU-logit selection equals the
CPU's (373, 337, 10, 185, 236, 197, 286, 246). CPU oracle 0.939 s against 0.020 s for the router
and 24 dispatches. The attention, the convolution, the 8 global layers and the served graph remain.

**The type census, corrected (round 14)** (record: `sim.json`, prediction:
`predictions/round14.md`): the expert types are not what rounds 4/5 recorded. The census (the
probe's FFN over every layer, expert 0) finds the gate/up is **IQ2_XXS** on the 0-39 layers
(including the global-attention layers 5, 11, ...), and the down is **IQ3_XXS on 0-39** and
**IQ4_XS on 40-47**. No layer has an IQ2_S gate/up, so the IQ2_S matvec added this round is
unexercised by the subject model. The layer-5 (global) FFN matched with the actual types at
**1.967e-6, cosine 1.000000000**. The prediction's IQ2_S witnesses are recorded unrealised; the
next type to port is the **IQ4_XS down for the last 8 layers**.

**The IQ4_XS down, and a latent f16 bug (round 15)** (record: `sim.json`, prediction:
`predictions/round15.md`): layer 40's gate/up is **IQ2_S** - the first real target of round 14's
kernel, which matches at 1.073e-6 - and its down is IQ4_XS. The first FFN attempt failed at
0.948/cosine 0.695; the new `--metal-iq4` debug showed the GPU's values uniformly ~160x small, i.e.
the shared `f16_to_f32` added the implicit 1 to **subnormal** f16s. The IQ4_XS's `d` values are
subnormal; the IQ2_XXS/IQ3_XXS/IQ2_S `d` values are normal, so the bug was latent since round 10.
Fixed, the IQ4_XS block dequantises **bit-exactly** (max 0.000e0) and the FFN matches at
**1.848e-6, cosine 1.000000000**. All 48 layers' experts now have GPU kernels: the gate/up
IQ2_XXS/IQ2_S, the down IQ3_XXS/IQ4_XS.

**The Q6_K matvec, and the dense half (round 16)** (record: `sim.json`, prediction:
`predictions/round16.md`): `blk.0.attn_q.weight` is **Q6_K**, 6,144 x 4,608, 23,224,320 B, as the
census said. The 210-byte block has no grid and no signs, so none of the expert kernels applied.
The first GPU attempt disagreed on **997 of 2,048** values - every value in the second 128-value
half - because the scale index omitted the `n/16` base (`8*hf`); fixed, the dequantisation is
**bit-identical** over 8 blocks (0 of 2,048 disagree) and the 6,144-row matvec matches the
dequantise-then-dot oracle at **max |diff| 5.960e-6, cosine 1.000000000**. The GPU dispatch takes
**0.007 s**; the CPU oracle **0.313 s** (it dequantises all 28.3 M values first, above the
predicted 0.03-0.20 s band). Q6_K is the type of `attn_q`, `attn_gate`, `attn_output` on the 40
sliding-window layers and of the whole 201,024-row LM head. The remaining dense types are **Q8_0**
(`attn_k`, `attn_v`, `attn_rel`) and **Q4_K** (`token_embd`); the attention mechanisms and the
served graph are still absent, so the KPI remains 0.000.

**The dense type closure (round 17)** (record: `sim.json`, prediction: `predictions/round17.md`):
the census holds - `blk.0.attn_k.weight` and `attn_v` are **Q8_0** (1,024 x 4,608), `attn_rel` is
**Q8_0** (768 x 4,608), and `token_embd.weight` is **Q4_K** (201,024 x 4,608). The Q8_0 34-byte
block dequantises **bit-exactly** over 8 blocks, and the three matvecs match the dequantise-then-dot
oracle at **4.172e-6 / 5.364e-6 / 5.603e-6, cosine 1.000000000**, with dispatches of
**1.3 / 0.7 / 1.0 ms** (CPU 0.034 / 0.044 / 0.019 s). The Q4_K 144-byte block is checked the way
the graph reads it - one 4,608-value row (token 32269, 18 blocks) - and is **bit-identical**. Every
dense tensor the graph reads now has a GPU path; the attention mechanisms (row-L2 clips, relative
position bias, per-query sink), the f16 norms and the served graph are what remain.

**The row/tap mechanisms (round 18)** (record: `sim.json`, prediction: `predictions/round18.md`):
the static 4-tap convolution, the dynamic-tap branch (layer 5's weights with synthetic per-token
taps), the Q/R scale-then-L2-clip and the V per-head RMS norm now have Metal kernels
(`conv_taps`, `conv_taps_dynamic`, `scale_clip_rows`, `vnorm_heads`; probe `--metal-attn`). Against
the reference forward's own helpers on layer 0's real projections for tokens 32269/11/156558: K
**9.537e-7**, clip q **0.0**, clip r **9.537e-7**, V norm **9.537e-7**. The V convolution and the
dynamic branch missed the pre-registered 1e-6 band against `InklingRef::convolve` (**3.815e-6** and
**1.907e-6**) - and were **bit-identical (0.0)** to an FMA-contracted evaluation of the same formula,
because Metal contracts `acc += w * x` by default while the Rust reference rounds multiply and add
separately. So F1's named causes (tap order, history direction, epilogue scale) are excluded, the
pre-registered band is recorded refuted, and the probe now checks the contracted oracle. The
relative-position bias, the sink softmax and the value-weighted sum - the rest of the attention
block - are next, then the served graph.

**The attention block (round 19)** (record: `sim.json`, prediction: `predictions/round19.md`): the
reference block is now `InklingRef::attention_block`, called by `forward` itself and by the probe,
so the oracle is the code path the reference runs (it can also emit its padded `[t][h][n_tok]`
scores). Two Metal kernels close the mechanisms: `attn_scores` (`(q.k)/sqrt(128) + dot(rel_bias[age], r)`,
window/causal masked) and `attn_sink_sum` (one threadgroup per token/head; lane 0 forms the softmax
with the sink as a value-zero key, the lanes share the value sum). On layer 0, tokens
32269/11/156558: scores **4.053e-6** (cosine 1.000000000, |score|max 13.328), the sink sum over the
CPU scores **4.768e-7**, the full GPU chain **1.550e-6**; each dispatch **0.3 ms**. The window mask
and the `age >= rel_extent` mask are implemented but not exercised at 3 tokens, and the sink
projection is still the CPU dequantise-then-dot path. What remains of a layer: the output gate,
output projection, post-convolution, the residual/block rule, the MoE and the stateful session -
then the served graph.

**The attention tail (round 20)** (record: `sim.json`, prediction: `predictions/round20.md`): the
reference tail is now `InklingRef::attention_tail` (gate, output projection, post-conv), called by
`forward` and by the probe. `attn_gate` and `attn_output` are both **Q6_K** (28,311,552 values,
23,224,320 B each), and the round chains the gate Q6_K matvec + a new `sigmoid_mul` kernel, the
transposed `attn_output` matvec (4,608 x 6,144, 24-block rows) and the 4,608-channel 4-tap
post-conv from round 19's **GPU** attention rows. Against the reference: gate **1.311e-6**,
projection **2.861e-6** (cosine 1.000000000), post-conv **4.768e-7**, whole tail **3.338e-6**
(cosine 1.000000000); dispatches **9.3 / 2.5 / 0.8 ms**. The gate's 9.3 ms sits near the 10 ms band
and is dispatch-time variation, not a correctness signal. What remains of a layer: the block
residual rule, the residual-mix queries, the MoE path and the stateful session - then the served
graph.

**The pre-MoE path (round 21)** (record: `sim.json`, prediction: `predictions/round21.md`):
`mix_states` is now public and the probe holds the residual mix (`mix_weights`, one threadgroup per
query: 256-lane tree reductions of the sum of squares and of the score dot; `mix_apply`), the
4,608-wide weighted RMS (`rms_norm_w_rows`) and the residual add. The 2-state/1-query mix (two
independently produced states: the layer input and round 20's GPU tail) lands at **3.815e-6**,
cosine 1.000000000; the 9-state/3-query mix (two real states plus seven scaled compositions) at
**1.335e-5**, which **refutes** the pre-registered 1e-5 band. The probes that localise it: the GPU
weights differ from the reference weights by **6.258e-7** max, and the weighted sum given the
reference weights lands at **1.907e-6**, so the residue is a weight error multiplied by the ~20
spread between constructed states - f32 summation order against the reference's f64 sums, not a
weight-table or inv-norm-sharing bug. The band is re-registered at **2e-5** with the two component
witnesses (weights <= 1e-6, apply <= 2e-6) asserted alongside it. The ffn norm is **3.576e-7** and
the residual add **0.0** (bit-exact); dispatches **0.8/0.3 / 0.5/0.3 / 0.3 / 0.3 ms**. A first
one-thread-per-query kernel summed serially in f32 and measured 3.242e-5 on the 2-state case and
12.7 ms at 9 states; the tree form is both more accurate and inside the band. What remains of a
layer: the MoE (router, SITU, expert matvecs - kernels exist, not yet wired), the block-stack
bookkeeping and the stateful session - then the served graph.

**The routed MoE, end to end through the FFN half (round 22)** (record: `sim.json`, prediction:
`predictions/round22.md`): `moe_sel` is public and `router_logits` is new, so the probe can chain
layer 0's ffn path from the round-20 GPU attention tail - ffn mix (one state, the block rule pushed
`inp_sa` instead of adding it), ffn norm, the F32 router, top-8 with the `exp_probs_b` bias, the
renormalised weights, eight **IQ2_XXS** gate/up experts with SITU, IQ2_XXS/IQ3_XXS downs, then the
4-tap `ffn_post_conv` and the residual add. Against `moe_sel` + `convolve` on the CPU ffn row: input
**1.788e-7**, routed MoE **6.676e-6** (cosine 1.000000000), FFN close **5.245e-6**, and the selected
ids are **exactly equal on all three tokens** (32269 -> 296,132,277,316,112,31,188,18; 11 ->
112,76,132,17,350,125,216,55; 156558 -> 121,316,112,141,254,55,17,224). The router's **1.240e-5**
refutes its 1e-5 band; a same-input run (reference logits on the GPU row) gives **1.264e-5**, so the
residue is the kernel's serial f32 dot against `rows_dot`'s four accumulators, and the band is
re-registered at 2e-5 with selection equality asserted separately. Dispatch: router **3.2 ms**,
experts **33.3 ms**, GPU segment **79 ms** (no expert cache; the CPU reference calls are excluded
from that wall). A layer's FFN half is now one GPU chain; what remains for a whole layer is the
attention half's *inputs* (the projections, wired from the embedding row), the block-stack
bookkeeping and the stateful session - then the served graph.

**The attention half's inputs from the raw token row (round 23)** (record: `sim.json`, prediction:
`predictions/round23.md`): `token_embd` is **Q4_K**; the row is dequantised on the GPU and is
**bit-identical** to `dequant_blocks` (0.0) on all three tokens, then `token_embd_norm` and
`attn_norm` run as `rms_norm_w_rows`. The row lands at **1.907e-6** (|row|max 26.29) against the
pre-registered 1e-6 - one f32 ulp of the reference's f64 sum of squares - so that band is
re-registered at 5e-6 with the dequant asserted bit-exact underneath it. The four projections on
the GPU row: **q 1.287e-5** (6,144 rows), **k 1.812e-5**, **v 1.526e-5**, **rel 2.003e-5** (all
pre-registered at 1e-5, all refuted on this row), with cosines 1.000000000 and the deltas at
1.3-2.0e-6 of the projections' own magnitudes; re-registered at 5e-5. The clip/vnorm stage on the
**same** GPU projections is **q 0.0, k 0.0, v 9.537e-7, rel 9.537e-7**, and the whole chain (GPU
row -> GPU projections -> GPU clip) lands at **q 1.073e-5, k 1.812e-5, v 6.914e-6, rel 1.287e-5**
inside the pre-registered 2e-5, cosines 1.0. Dispatch: q **1.6 ms** per token (round 20's 6-9 ms
was a per-dispatch weight buffer), k/v 0.6 ms, rel 0.7 ms, clips 1.8 ms total, stage upper bound
**17.0 ms**. A whole layer's inputs and its FFN half are now one GPU chain from the token id; what
remains for a whole layer is the block-stack bookkeeping (the `il % 6` push rule, `l_out`, the
global layers' tau scaling) and the stateful session - then the served graph.

**One whole layer, and the block stack (round 24)** (record: `sim.json`, prediction:
`predictions/round24.md`): `forward` is now `forward_upto(upto)` + the output head, one code path, so
the reference can hand a port `(cur, blocks)` after any layer. Two wiring bugs fell out of the first
comparison against the graph's **own** layer output, both invisible to every per-stage witness
because their oracles inherited the same wiring:

- layer 0's ffn mix reads **two** states, the pushed `inp_sa` and the attention tail;
  round 22 read one (the tail) and built its oracle the same way;
- the attention chain had been fed the raw k/v **projections** since round 18 - the conv kernels
  were tested against `convolve` and never spliced into the chain.

With both fixed: layer 0 vs `forward_upto(1)` = **5.960e-6** (cosine 1.000000000; the layer rebuilt
from public methods is 3.815e-6 from the graph, the GPU tail 1.669e-6), the block stack after layer 0
is exactly **one state** - the token-normed row - at **1.907e-6**, and the ffn input on the corrected
two-state mix is **6.258e-7** with the routed MoE at **5.484e-6** and the same eight ids. Layer 1's
attention mix (two states: the pushed row and layer 0's output) lands at **1.144e-5** - the
pre-registered 1e-5 **refuted**, weights **1.788e-7**, apply-given-ref-weights **1.907e-6**, so the
band is re-registered at 2e-5 as in round 21; its q/k/v/rel projections on the GPU row are
**1.621e-5 / 1.907e-5 / 2.480e-5 / 1.812e-5**, the clip/vnorm **q 0.0, k 2.861e-6** (2e-6
**refuted**, re-registered 5e-6), **v 4.768e-7, rel 9.537e-7**, and the layer-1 input stage takes
**5.6 ms**. `--forward` reproduces the pre-refactor logits **bit for bit**, and `INKLING2_TRACE_DUMP`
(env-gated) is what localised the mismatch to `ffn_inp-0` in one run. Layer 1's attention arithmetic
and its `cur += inp_sa` are the next round; the two-state ffn mix at layer 1 needs that tail.

### M4 — toward parity (KPI 1-6.49)

- The remaining levers are the ones the retired lane already measured: expert-cache sizing, slab
  reads, thread placement, and the position-inside-one-process effect. None of them is a reason to
  skip M1-M3.
- **Prediction**: written per round, as a band, never as a point.

## The honest prior, restated

The target is another architecture's measured number through the same instrument. Inkling-2-Small
has 31% more weight to stream and ~3.85 GB of active experts per token, so parity is not free and
may not be reachable on this host at all. The campaign exists to measure that, not to assume it.
