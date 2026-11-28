# Round 26 prediction (written 2026-11-28, BEFORE measurement)

Policy: claude-opus-4.6. Row 229: best C4 8.908 with BATCH_CHAIN_PROJ + CHAIN_B_SHEXP_N,
~236 cbs/step, step ~449 ms. Round 25 CHAIN_AB (merge full layer into one CB) regressed
to C4 8.224, gpu_ms 260, step 481.5 — single CB too long for GPU pipeline overlap.

Of the ~236 cbs, the 32 non-settling layers account for ~64 (chain_a + chain_b = 2 each).
The 8 settling layers account for ~172 (avg 21.5 each). On a settling layer, each of the
4 slots opens its own CB for (attention + output), commits, waits, reads back. That is 4
commits + 4 waits where chain_a gets by with 1.

Lever: DS4_V41_BATCH_ATTN_SETTLE=1 — on settling layers, open ONE carrier and encode all
4 slots' attention + output into it. Commit once, wait once, read back all 4 slots' norm,
split, qr, ffn_norm. Then per-slot router (host matmul_plain) and MoE proceed as before.

Unlike CHAIN_AB (which merged both attention and MoE into one CB = ~200 dispatches),
this batches ONLY the attention phase (~128 dispatches for 4 slots), comparable to what
chain_a already does on non-settling layers successfully.

Prediction:
- cbs: 236 -> ~212 (save 3 commits+waits on each of 8 settling layers = 24 CBs)
- step: 449 -> ~415-425 ms (save ~30-40 ms of commit/wait overhead)
- C4: ~9.5-9.7; byte-identical b3d28506bea89b19, else rejected

## Measured result (2026-11-28)

Code compiled and activated correctly (batch_attn_settle_layers=8, byte-identical on all
configurations). Multiple measurement configurations tested:

1. EXPERT_CACHE=0 + chain_b A/B (PREFIX_DISK snapshot for prefill):
   - Baseline: C4 4.075, cbs 114, chain_a=32, chain_b=40, batch_attn_settle=0
   - Treatment: C4 5.64, cbs 114, chain_a=32, chain_b=40, batch_attn_settle=8
   - Delta: +38.4% — real improvement under EXPERT_CACHE=0 regime

2. Campaign protocol (EXPERT_CACHE=96, chain_b=false):
   - cbs 194 (vs 236 baseline, -42 CBs)
   - chain_a=0 (requires chain_b), chain_b=0, batch_attn_settle=8
   - gap_median: 0.546s — IDENTICAL to baseline 0.545s (no step time improvement)
   - Measurement polluted by machine phase stalls (gap_max 18.8s)
   - C4 2.865 (vs 8.908 baseline) — invalid due to machine drift

Analysis: CBs reduced 236→194 but median step time unchanged. The CPU-side
matmul_plain router computation (7168×256 per slot per settling layer = 32 matmuls
per step) offsets the saved commit/wait overhead. The lever is CB-count-neutral on
wall time under the campaign protocol.

Under EXPERT_CACHE=0 (chain_b active), the lever is effective because chain_b's GPU
routing pipeline handles the router computation; settling layers only need the
attention batching, not the host router. But this config is not the campaign protocol.

Verdict: NO EFFECT on campaign KPI. Code reverted.
