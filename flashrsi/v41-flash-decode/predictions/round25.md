# Round 25 prediction (written 2026-11-28, BEFORE measurement)

Policy: claude-opus-4.6. Row 229: C4 8.908 with BATCH_CHAIN_PROJ + CHAIN_B_SHEXP_N,
~236 cbs/step, step ~449 ms. On 32 chain_a layers, the carrier (chain_a) commits and
waits, Phase B reads AttnAfterBuffers to host Vecs, then router_then_routed_moe_n_wide
re-uploads them — a GPU→CPU→GPU round trip that serialises each layer into two
commit+wait cycles.

Lever: DS4_V41_CHAIN_AB=1 — on the 32 chain_a layers, encode chain_b into the carrier
CB directly, using AttnAfterBuffers device buffers: router reads ffn_norm via x_dev
(already supported by encode_router_select), shared expert and tail read after_attn /
ffn_split via blit into contiguous staging buffers, all in the same carrier. One commit
per layer instead of two; Phase B readback and re-upload eliminated.

Prediction:
- cbs: 236 -> ~204 (save 32 chain_b CBs)
- step: 449 -> ~410-425 ms (save sync + ~42 MB memcpy per step)
- C4: ~9.5-10.0; byte-identical b3d28506bea89b19, else rejected
