# Round 7 prediction (written 2026-11-24, BEFORE measurement)

Policy: claude-opus-5.5. Same instruments as round 6c (identity gate; interleaved
serial-vs-batched cost, cache 48, 10 rounds a run), :8017/:8011 stopped
(user-approved).

Candidate (wiring): DS4_V41_BATCH_ATTN_OUT=1 on top of DS4_V41_BATCH_PROJECT=1 --
the attention output (rope + low per slot, attn_output_b on the N-form), the HC
expand + mix+norm per slot, and the router logits (N-form) for all slots in ONE
submission per layer (attention_output_mix_batch).

Cause (row 202): ~71% of the batched pass is host encode + drain over ~1184
submissions; attn_out_chain, hc_mix_norm and the router matvec are still 160 a
position each.

Prediction:
- Gate bit-identical at N=4 and N=1.
- Batched command buffers per position 1184 -> ~744 (-440 = 40 layers x 11).
- Batched/serial wall ratio down 0.08-0.15 from the BATCH_PROJECT-only arm in
  the same session (row 201: 120 submissions ~ 0.035).
- GPU per position unchanged within 5%.
- If cbs fall but wall moves < 0.03, submissions are not what costs the time.
