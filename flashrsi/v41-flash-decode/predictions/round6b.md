# Round 6b prediction (written 2026-11-24, BEFORE measurement)

Policy: claude-opus-5.5. Instrument: tests/v41_project_token_axis.rs probe
(registered synthetic Q5_K weights, BridgeCost GPU time, 30 alternated rounds).

Candidate (kernel): ds4_laguna_q5_K_matvec_fast_tok{,_r}_f32 -- one threadgroup
takes up to 4 tokens, loads each Q5_K block's quants, high bits and scales into
registers once, and dots them against every token. Opt-in: DS4_V41_Q5K_TOK=1.

Cause (row 199): the grid-y token axis re-streams the weight once per token, so
N=4 costs 0.690x of four single rows instead of ~0.25x.

Prediction:
- Gate: bit-identical per token to the single-token kernel (the per-token
  arithmetic is unchanged in order and lanes).
- Probe at N=4: GPU ratio 0.35-0.45 (from 0.690); at N=2: 0.55-0.65 (from 0.791).
- If N=4 stays above 0.60, the cause is wrong: the kernel is not bound by weight
  streaming at this size (it is arithmetic- or latency-bound per row instead).
