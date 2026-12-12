# Round 16 - the output head: final mix, output norm, and the 201,024-row Q6_K

Written 2026-12-12, before the head code is compiled. Round 15 closed layer 47,
the last layer of the stack, with the last expert type pair (IQ2_S gate/up +
IQ4_XS down) at relative 7.824e-7. There is nothing left above layer 47 but
the head: the reference's `build_output` does three things after the stack -
`mix(blocks, cur, output_res_query)` with **one** query over the eight pushed
snapshots plus the final row, `build_norm(output_norm, RMS)`, and
`build_lora_mm(output, ...)` with the Q6_K 201,024-row matrix, then the
softcap and the slice to the unpadded 200,058-token vocabulary.

## What was read before predicting

- `InklingRef::forward` is `forward_upto(48)` plus exactly this head, so
  `forward(tokens)` is the oracle for the head's output. Its head uses
  `mix(..., nq = 1)`; the shape's `final_logit_softcapping` and
  `unpadded_vocab_size` are read from the GGUF (30.0 and 200,058 in the
  shape's own test vector).
- The probe already has every kernel the head needs: `mix_weights` +
  `mix_apply` (the attention mix), `rms_norm_w_rows`, and
  `dense_matvec_q6k`, whose 210-byte / 256-value block and per-row block
  count were registered against a synthetic row at max 1e-3 absolute and
  cosine 0.999999 in the old contract.
- The head's weight is 760 MB of Q6_K; the probe will bind it once and run
  the matvec three times (the reference post-norm row, the GPU's own head
  chain on the reference stack, and the GPU chain on **our** layer-47
  output), taking the last position for the logits comparison because
  `forward` returns the last position only.
- The block stack at the head is the same eight snapshots layer 47's mix
  read (`blocks` from `forward_upto(47)`), plus the final row; so the head
  mix is again nine states, with `nq = 1`.

## Prediction

The KPI is flat at 0.000 (no served path; this is the last layer-side
mechanism before the session).

- **W1** the head's 9-state, one-query mix on the reference's own stack:
  relative max <= 5e-5 of |mix|max, cosine >= 0.999999; absolute printed.
- **W2** `output_norm` on the GPU's own mix rows (isolated): max |diff|
  <= 1e-5, cosine >= 0.999999; the chained figure (CPU norm of the CPU mix)
  is printed.
- **W3** the Q6_K head kernel on the **reference's** post-norm row (mix and
  norm on the CPU, so the head is the only stage under test) against
  `forward(tokens)`: max |diff| <= 1e-3, cosine >= 0.999999; relative
  printed; the argmax and the top-5 ids equal.
- **W4** the head's full kernel chain (GPU mix + GPU norm + GPU Q6_K) on the
  reference stack against `forward(tokens)`: relative max <= 5e-5 of
  |logit|max, cosine >= 0.999999, argmax equal.
- **W5** the same chain fed with **our** layer-47 output in place of the
  reference's final row (the eight snapshots are the reference's):
  relative max <= 5e-5, cosine >= 0.999999, argmax equal.
- **W6** the logits carry exactly 200,058 values (the unpadded vocabulary,
  padded rows dropped) and, with the softcap in force, no |logit| exceeds
  the cap; dispatch times printed.
- **W7** the frozen reader prints 0.000 and exits 0.

Instrument: `--metal-mix --proj --attn --head --layer 47 --tokens
100,200,300,400,500,600,700,800`.

## Falsifiers

- **F1** the head mix differs while the layer-47 mix held -> the one-query
  path or `output_res_query`'s row is bound wrongly (the layer mix is nq=3).
- **F2** `output_norm` differs -> the epsilon or the weight is wrong at the
  head (the layer norms are a different tensor).
- **F3** the Q6_K head differs on the reference row while mix and norm hold
  -> the 210/256-byte block layout or the 18-block row stride is wrong at
  201,024 rows, not at the layer tensors.
- **F4** the kernel chain (W4) is outside its band while W1-W3 hold -> the
  head's states are not the reference's stack (an extra push, or the wrong
  final row).
- **F5** the chain on our layer-47 output (W5) is outside while W4 holds ->
  the head amplifies the layer's residue beyond the registered bound, and
  the amplification factor is the witness.
- **F6** the logits length is not 200,058 or a |logit| exceeds the cap ->
  the pad slice or the softcap is wrong.
- **F7** the reader exits non-zero or prints anything but 0.000.

## What this round is not

Not the stateful session, not the served path, not the 48-layer chain on our
own state: every layer but 47 is still the reference's, so W5 is the head on
our final row, not a full-model GPU forward.
