# Round 17 - Q8_0 and Q4_K: the last two dense types

Written 2026-12-11, before the kernels run.
Round 16 closed Q6_K, the type of the attention q/gate/output projections and the LM head. Two
dense types remain in the graph:

- **Q8_0** (34 B per 32 values): `attn_k` and `attn_v` on every layer (1024 output features at
  4,608 inputs) and `attn_rel` (768 x 4,608). The block is `d(half) qs[32](i8)`: no scale byte per
  group, one f16 per 32 values.
- **Q4_K** (144 B per 256 values): `token_embd.weight`, the 201,024-row embedding. The graph reads
  one 4,608-wide row per token, so the kernel this round needs is the **row dequantisation**, not a
  full matvec. The block is `d dmin scales[12] qs[128]`, with the 6-bit-packed scale/min pairs and
  the low/high nibbles of `qs`.

Both CPU dequantisers already exist (`dequant_q8_0`, `dequant_q4_k`) and the reference forward
uses them, so each GPU kernel has an oracle on the same bytes.

## The prediction

| field | value |
|---|---|
| metric | single-stream served decode tok/s, Inkling-2-Small on the ds4 engine |
| direction | flat |
| value | **0.000**, unchanged |
| basis | the served arm still refuses at load; this round adds kernels, not a served graph |

Witnesses, stated as predictions too:

- **W1** the tensor census confirms the plan: `blk.0.attn_k.weight`, `blk.0.attn_v.weight` and
  `blk.0.attn_rel.weight` are **Q8_0**, and `token_embd.weight` is **Q4_K**;
- **W2** the Q8_0 block dequantisation is **bit-identical** to the CPU over the first 8 blocks of
  `blk.0.attn_k.weight` (256 values): max |diff| **0.0**;
- **W3** the fused Q8_0 matvec over `blk.0.attn_k.weight` (1,024 x 4,608) and
  `blk.0.attn_rel.weight` (768 x 4,608) on `x[i] = sin(0.017 i)` matches the dequantise-then-dot
  oracle at max |diff| **<= 1e-3**, cosine **>= 0.999999**; each dispatch **<= 0.005 s**;
- **W4** the Q4_K block dequantisation is **bit-identical** to the CPU over one full 4,608-value
  embedding row (18 blocks), and the GPU/CPU values match at max |diff| **0.0**;
- **W5** no served change: the reader is not re-run, `kpi` is null, the campaign's measured KPI
  stays **0.000**.

## Falsifiers

- **F1** any of those four tensors has a different type -> the plan's census is wrong; report the
  actual type and port nothing speculative;
- **F2** a dequantisation is not bit-identical -> the block layout was misread (`qs` signedness,
  the `q4k_get_scale_min` packing, or the nibble order);
- **F3** a matvec falls outside 1e-3 / 0.999999;
- **F4** a dispatch exceeds 0.005 s -> it works but is not yet a lever;
- **F5** the served KPI moves.

## What this round is not

It is not the attention block (the row-L2 clips, the relative-position bias, the per-query sink),
not the convolution, and not the served graph. It is the type closure of the dense side: after
this, every dense tensor the graph reads has a GPU path, and the next round can be about the
mechanisms rather than the formats.
