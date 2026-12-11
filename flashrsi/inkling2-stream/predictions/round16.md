# Round 16 — the Q6_K matvec, the type the dense half of the graph is made of

Written 2026-12-11, before the first Q6_K kernel runs.
Rounds 10-15 ported the routed experts: IQ2_XXS and IQ2_S gate/up, IQ3_XXS and IQ4_XS down,
bit-exact dequantisation and matvecs that match the CPU oracle at ~1e-6. Every remaining dense
tensor in the graph is a k-quant, and the largest is Q6_K:

- `attn_q`, `attn_gate`, `attn_output` are Q6_K on the 40 sliding-window layers;
- `output.weight` (the 201,024-row LM head) is Q6_K;
- `token_embd` is Q4_K and `attn_k`/`attn_v`/`attn_rel` are Q8_0 — those are the next types, not
  this round's.

Q6_K is **210 bytes per 256 values**, with the 6-bit weights split across `ql`/`qh` and a signed
8-bit scale per 16-value group. The dequantisation is not a variant of the IQ grids: it has no
grid and no signs, so none of the kernels from rounds 10-15 can be reused for it.

## The prediction

| field | value |
|---|---|
| metric | single-stream served decode tok/s, Inkling-2-Small on the ds4 engine |
| direction | flat |
| value | **0.000**, unchanged |
| basis | the served arm still refuses at load; this round adds a kernel, not a served graph |

The round's **witnesses**, stated as predictions too:

- **W1** the Q6_K block dequantisation on Metal is **bit-identical** to the CPU
  (`ds4_engine::glm5_stream::dequant_blocks`) over the first 8 blocks of `blk.0.attn_q.weight`
  (2,048 values): max |diff| **0.0**;
- **W2** the fused Q6_K matvec over `blk.0.attn_q.weight` (6,144 x 4,608) on the deterministic
  probe input `x[i] = sin(0.017 i)` matches the CPU oracle (dequantise the row, f32 dot) at
  max |diff| **<= 1e-3** and cosine **>= 0.999999**;
- **W3** the 6,144-row dispatch takes **<= 0.010 s**, against a CPU oracle of **0.03-0.20 s** on
  this host (the tensor is 23.2 MB of Q6_K; 28.3 M multiply-adds);
- **W4** no served change: the KPI reader is not re-run (the served arm cannot move), so the round
  records `kpi: null` as rounds 8-15 did, and the campaign's measured KPI stays **0.000**.

## Falsifiers

- **F1** the dequantisation is not bit-identical -> the `ql`/`qh` nibble packing or the scale
  layout was misread, and no matvec result can be trusted;
- **F2** cosine below 0.999999 or max |diff| above 1e-3 -> the matvec disagrees;
- **F3** the GPU dispatch is slower than 0.010 s -> the kernel works but is not yet a lever, and the
  round reports the number rather than the intention;
- **F4** `blk.0.attn_q.weight` is not Q6_K -> the type census in the plan is wrong for this tensor;
  the round reports the actual type and ports nothing speculative;
- **F5** the served KPI moves -> something other than this round changed the served path.

## What this round is not

It is not the attention block, not the LM head, and not a served token. It is the first half of the
dense side: the type that carries three of the four attention projections and the whole output
projection. Q8_0 (k/v/rel) and Q4_K (embedding) follow, then the attention mechanisms themselves
(the row-L2 clips, the relative-position bias, the per-query sink), then the graph and the server.
