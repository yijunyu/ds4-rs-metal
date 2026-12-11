# Round 23 - the attention half's inputs, from the raw embedding row

Written 2026-12-11, before the input-stage section runs.
Rounds 10-17 measured the four attention projections as kernels on **CPU-produced** rows, and
rounds 18-22 chained the block, the tail, the mix and the MoE from **CPU-produced** projections.
The one piece a whole layer still needs from the graph is the row the projections read: layer 0's
`in_q` is the raw `token_embd` row (`token_embd` is Q4_K), through `token_embd_norm` and
`attn_norm`, and then `attn_q` (Q6_K), `attn_k`/`attn_v`/`attn_rel` (Q8_0) on that row, followed
by the per-head q scale + L2 clip, the k clip, the v per-head RMS and the r scale + clip.

This round runs exactly that stage on Metal - `dequant_q4k` for the three token rows,
`rms_norm_w_rows` twice, the Q6_K/Q8_0 matvecs on the **GPU-produced** rows, and
`scale_clip_rows`/`vnorm_heads` on the **GPU-produced** projections - and compares it against the
reference's own path (`dequant_blocks`, `rms_norm_w`, the four projections, `clip_row`,
`rms_norm_plain`). Three levels of witness are recorded: the row (`in_q`), each projection against
a CPU dot on the same GPU row, the clip stage against the reference clip of the same GPU
projection, and finally the whole stage (GPU row -> GPU projections -> GPU clip) against the
reference's clip of its CPU projections from its CPU row.

## The prediction

| field | value |
|---|---|
| metric | single-stream served decode tok/s, Inkling-2-Small on the ds4 engine |
| direction | flat |
| value | **0.000**, unchanged |
| basis | the served arm still refuses at load; this round wires the layer's input stage, not a served graph |

Witnesses, stated as predictions too:

- **W1** the GPU row (Q4_K dequant + both norms) matches the reference `in_q` at max |diff|
  **<= 1e-6**, cosine **>= 0.999999**;
- **W2** the four projections on the GPU row match CPU serial dots on the same row at max |diff|
  **<= 1e-5** (q 6,144 rows; k/v 1,024; rel 768), cosine **>= 0.999999**;
- **W3** the clip stage (`scale_clip_rows` q, k, r; `vnorm_heads` v) on the GPU projections
  matches the reference's `clip_row`/`rms_norm_plain` **applied to those same GPU projections**
  at max |diff| **<= 2e-6**;
- **W4** the whole input stage (GPU row -> GPU projections -> GPU clip) matches the reference's
  clip of its CPU projections from its CPU row at max |diff| **<= 2e-5**, cosine **>= 0.999999**;
- **W5** the q matvec is **<= 0.020 s** per token, k/v/rel each **<= 0.010 s**, and the whole
  input stage (dequant + norms + four projections + clip) is **<= 0.15 s**;
- **W6** no served change: the reader is not re-run, `kpi` is null, the measured KPI stays **0.000**.

## Falsifiers

- **F1** the row above 1e-6 -> the Q4_K row dequant or a norm's weight/placement;
- **F2** a projection above 1e-5 -> the type's block walk (Q6_K 210 B / Q8_0 34 B), the row
  orientation or the blocks-per-row;
- **F3** the clip stage above 2e-6 on the same projections -> the per-head scale indexing, the
  L2 threshold or the per-head grouping;
- **F4** the aggregate above 2e-5 with W1-W3 realised -> propagation through the projections;
- **F5** a timing band missed -> it works but is not yet a lever;
- **F6** the served KPI moves.

## What this round is not

It is not a whole layer against the reference's layer output: the convolution history, the
block-stack bookkeeping across layers and the session state are still outside. Layer 0 is
non-global, so the global layers' `tau` scaling and dynamic conv taps are not exercised. The
downstream blocks keep their existing, separately measured comparisons; this round changes which
row the projections read, not what the block does with their output.
