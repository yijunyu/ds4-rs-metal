# V4.1 reference logit dumps

The oracle a new V4.1 host is gated against. `v41_ref_dump.c` runs antirez's
engine one token at a time (`ds4_session_eval` → `ds41_graph_step`, T = 1, never
the prefill path) and records, per position, the token, the argmax, the argmax
logit and an FNV-1a 64 hash of the raw logit **bytes**. Byte-level on purpose:
our host runs on his kernels first (`V41_BRIDGE_SOURCE`), so the bar is
bit-identical rather than a tolerance and any difference is the host.

    sh build.sh                  # needs `make ds4` in the upstream tree first
    cd ~/work/ds4-main-8db1d1d   # the engine loads its metal sources from ./metal
    ./v41_ref_dump -m <V4.1 Q2 gguf> --prompt-file <f> --n 12 --ctx 4096 --out <dir>

Recorded against `ds4-main-8db1d1d`. The bridge was synced to `3ac9b79` on 2026-12-19; the router-softplus kernels are kept at the `8db1d1d` expression until this fixture is re-dumped. Upstream's
`0719a0b` changed the Metal router softplus afterwards and V4.1's router takes
that path, so a bit-identical gate has to name one commit.

## Checked in

`france_meander_*` — 12 teacher-forced positions of "The capital of France is
Paris. Explain in one sentence why rivers meander.", ctx 4096, SSD streaming on
(the Q2 file is ~341 GB; 93.78 GiB planned of the 128). Recorded 2026-10-10 in
19.8 s cold, 6.2 s warm.

Sanity signal, not a gate: position 9's argmax is 10175, which is position 10's
actual token.

## Negative control — the dump DOES discriminate

Changing one token (position 5 → 99) and re-running leaves positions 0-4
bit-identical and changes 5-11. Re-run it with `--tokens-file` after any change
to the harness: a dump that cannot diverge is not an oracle.

    positions identical: 0 1 2 3 4
    positions differing: 5 6 7 8 9 10 11

## Per-layer oracle (`v41_layer_tap.patch`)

`ds4_session_eval_layer_slice` covers the GLM and V4 graphs but **not** V4.1's, so
out of the box the only oracle is final logits — where a divergence anywhere in
forty layers gives one bit of information. The patch adds a read-back of
`g->residual` (4 x 5120, the HC-expanded hidden state carried between layers)
after every layer, behind `DS4_V41_TAP_DIR`.

    cd ~/work/ds4 && git worktree add --detach ~/work/ds4-v41-tap 8db1d1d
    cd ~/work/ds4-v41-tap && git apply <this patch> && make ds4
    DS4_V41_UPSTREAM_DIR=$PWD sh <repo>/crates/ds4_metal/tests/v41_ref/build.sh $PWD/v41_ref_dump
    DS4_V41_TAP_DIR=<dir> ./v41_ref_dump -m <gguf> --tokens-file <toks> --n 4 --ctx 4096 --out <dir2>

`residual.tsv`: pos, layer, stage, float count, fnv1a64 of the raw bytes, sum, max|v|.

Stages, with `DS4_V41_TAP_STAGES=1`: `embed` once per position before layer 0 —
the only checkpoint reachable before any layer exists — then up to 35 per layer plus
the compressed-KV and indexer rows on the layers and positions that have
them, in graph order: `pre`, `hc_flat_norm`, `hc_mix`, `hc_attn_split`, `attn_qr`,
`attn_q`, `attn_kv`, `attn_q_roped`, `attn_kv_roped`, `attn_kv_fp8`,
`attn_heads`, `attn_heads_out`, `attn_low`, `attn_block_preround`,
`x_attn_presum`, `x_attn`, `attn_norm`, `after_attn`, `hc_ffn_flat_norm`,
`hc_ffn_mix`, `hc_ffn_split`, `ffn_norm`, `block`, `x`, then the MoE
half — `moe_route_logits`, `moe_route_probs`, `moe_selected`,
`moe_route_weights`, `moe_shared_gate`, `moe_shared_up`, `moe_shared_mid`,
`moe_shared`, `moe_routed`, `moe_block` — and `residual`. 1401 rows a position
instead of 40.

`moe_selected` is six **int32** expert ids, not floats. The byte hash is still
the comparison that matters, but that row's sum and max columns read those ints
as floats and mean nothing (small ids become denormals, so they read as tiny
rather than as NaN).

The attention-side four are read inside `ds41_graph_before_attention`, not at the
layer boundary, because by the time the layer tap runs `g->norm` already holds the
**FFN** norm. A stage first labelled `norm` at the layer boundary was the FFN norm
mislabelled as the attention one; it is now `ffn_norm`.
`DS4_V41_TAP_FULL=1` also writes `pos<P>_layer<L>.f32` for a first-divergence diff.

It sits in `ds41_graph_layer`, not in `ds41_graph_step`'s loop, because every path
into the graph goes through that function. It drains the command buffer to read,
which changes timing and nothing else.

### Checked, not assumed

- **Logits are bit-identical with the tap on**, over 4 positions, against
  `france_meander_positions.tsv` taken without it. A tap that changed the
  arithmetic would be worse than none.
- **All 40 per-layer fingerprints at a position are distinct**, so the tap is
  reading the layer's own state and not a stale buffer.
- `france_meander_residual.tsv` holds 160 rows: 4 positions x 40 layers.
- `france_meander_stages.tsv` holds 2890 rows. 35 stages a layer are
  unconditional (2 x (1 embed + 40 x 35) = 2802); the other 88 are conditional -- the
  compressed-KV publish and the indexer, which exist only on the four KV
  publisher layers (2, 8, 14, 20) and, at compress ratio 2, only on odd
  positions, and the three Engram rows, which exist only on layers 1 and 14 --
  with the logits again bit-identical to the untapped dump. Checked on each
  widening: every row the previous fixture carried is present and bit-identical,
  and both position fingerprints are unchanged.
- `moe/pos0_layer{0,2}_ffn_norm.f32`, `moe/pos0_layer0_block.f32` and the five
  `index/*.f32` are `DS4_V41_TAP_FULL` dumps, checked in because they are the
  inputs the MoE and indexer gates start from. `v41_moe` and `v41_index` each
  assert every one of them hashes to its own fixture row, so a stale copy
  cannot be mistaken for a wrong kernel.

## What the first two matched stages establish

- **The F16 embedding table holds bf16-exact values** — all 5120 of this token's
  row have zero low mantissa bits. So the graph's BF16 round of `x` is a genuine
  no-op at layer 0, and that stage cannot test the rounding. Called out in the
  test rather than counted as coverage.
- At layer 0 the HC weights are {1,0,0,0}, so `x` is lane 0 of the embedding
  verbatim. Checked against `x_attn`, so a later HC mix cannot quietly change it.
- **A sequential f64 sum of squares reproduces the reference's tree reduction**
  once the BF16 round is applied, so the norm needed no imitation of the
  simdgroup reduction. If that ever stops holding, the tree is the thing to copy.
- The 1e-20 epsilon **does** discriminate at this stage: substituting V4's 1e-6
  changes the bits, so a port carrying the wrong epsilon fails here.

### Two traps this cost, both worth knowing

- `ds4_gpu_tensor_read` returns **1 on success**, like the rest of the Metal
  backend's int-returning calls. Read as 0-on-success, the tap silently wrote
  nothing while the run looked perfectly healthy.
- Before that, the tap was in `ds41_graph_step`'s loop and appeared not to fire
  at all. It did fire; the read was failing. Nine throwaway trace probes
  (`DS4_V41_TRACE`) settled which functions actually run — 80 calls to
  `ds41_graph_layer` for 2 positions, via 2 calls to `ds41_graph_step` — and
  were removed once the question was answered.

## A second, longer run (`long/`)

`france_meander_*` is twelve positions, which leaves `n_comp` at 1 on the
compressed path at layer 2 — a top-k of one is the identity, a gather of one is
a copy, and the indexer's per-row walk runs once. `long/` is a 16-position run
on a prompt that EXTENDS the same sentence, taken to reach `n_comp = 8`.

    ./v41_ref_dump -m <gguf> --prompt-file <longer prompt> --n 16 --ctx 4096 --out <dir>

- `long/layer2_stages.tsv` — the layer-2 rows only, 737 of the run's 25 543.
  Layer 2 is the layer those gates are about; keeping the rest would add two
  megabytes for nothing.
- `long/positions.tsv`, `long/tokens.txt` — the run's own fingerprints.
- `long/pos15_layer2_*.f32` — the inputs the gates start from.

**It is a separate fixture on purpose; the twelve-position one is not
replaced.** `ds4_gpu_stream_expert_split_ready` arms the routed MoE's
address-table kernels after four decode tokens with a half-full expert cache, so
a 16-position run is in a different MoE regime than the twelve-position one that
`v41_moe` compares against.

### What the overlap proves

The long prompt extends the short one, so the two runs must agree bit for bit on
their first twelve positions, and `v41_long_context` asserts exactly that. Two
separate reference runs, minutes apart, on a 341 GB streamed model, producing
the same logit bytes — which also means a stale copy of either fixture fails
rather than passing quietly.

## A third run, past the ring wrap (`wrap/`)

Every gate up to here had `raw_start == 0`: the 128-row raw KV ring was never
full, so the "tail then head" copy degenerated to one contiguous copy and the
modular arithmetic was never exercised. `wrap/` is position 131 of a
132-position run, where the ring is full and `raw_start` is `(132 - 128) % 128`
= 4 — live rows 4..127 then 0..3 — and `n_comp` is 66.

    ./v41_ref_dump -m <gguf> --prompt-file <4000-char prompt> --n 132 --ctx 4096 --out <dir>

Only position 131's layer-2 rows are kept (49 of the run's ~211 000), plus the
inputs those gates start from. Re-running the dump reproduced the same 49 rows
byte for byte, which is the check that the fixture is not a one-off.

### What it reaches that nothing else does

- the ring wrap, with reading from 0 instead of 4 shown to change the answer;
- 194 keys through the mixed attention, against 24 at position 15;
- a 66-wide indexer score and a 66-wide top-k.

### Still out of reach at any size this suite runs

- `kernel_argsort_merge_f32_i32_desc`, which `ds4_gpu_indexer_topk_tensor` needs
  only above **128** candidates, i.e. `n_comp > 128`, i.e. position 257 and up.
  `v41_long_context` pins our refusal of that shape so the gap cannot be
  mistaken for coverage.
- layer 20's candidate blocking (`kernel_dsv41_candidate_blocks`), which arms at
  `(start + 1) / ratio >= 1024`, i.e. position 2047 and up.
- `kernel_dsv41_indexer_pack`, inside `#ifdef DS4_METAL_HAS_TENSOR` and so
  absent on pre-M5 hardware entirely.
