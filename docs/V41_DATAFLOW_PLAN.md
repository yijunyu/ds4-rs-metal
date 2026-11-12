# Stage-dataflow rewrite: one submission per non-index layer

The campaign's remaining gap is host-side: a served step is 159 ms with 78 ms
of GPU busy, 31 ms of encode and 45 ms of drain across 146 submissions. The
drain is not recoverable wait-by-wait -- removing the project wait on 32 layers
measured 160.17 against 160.11 -- but that experiment removed only the WAIT, not
the commit. Merging the submissions also removes the commit and the completion
delivery, which is untested.

## The chain that can merge

Per layer the engine submits, in order:

1. `hc_mix_norm_then_project` -> `attn_project` cb. Produces `split`, `q`, `kv`
   (device), and `norm`/`qr` (host, read by the compressor/indexer on the eight
   index-source layers).
2. `attention_output_then_after_attention` -> `attn_out_chain` cb. Encodes the
   attention itself (`heads_from`), the low-rank output, the HC expand/mix, and
   the router.
3. `encode_routed_moe` -> `routed_moe` cb. Needs `ffn_norm` (host) and the
   router's `selected` ids (host, for the expert cache).

Stages 1 and 2 have no host readback between them once the split stays on the
device (`HcProject::split_dev`, already done) EXCEPT on the index-source layers,
where `norm`/`qr` feed the compressor and indexer. So on 32 of 40 layers stages
1+2 can be one submission. Stage 3 cannot join until the expert cache can read
`ffn_norm` and the selection on the device, which is the slot-map project.

Target: 146 cbs -> ~106, i.e. 72 -> 32 of the per-layer pairs.

## Steps, each verifiable on its own

1. **Split the encoders from their commits.**
   `hc_mix_norm_then_project` and `attention_output_then_after_attention` each
   create a `CommandBuffer`, encode, commit, wait and (when capturing) read back.
   Add `encode_*_into(cb, ...)` variants that take a caller-owned command buffer
   and, for now, are only legal with `capture = false` (no readback). Keep the
   existing wrappers delegating to them so behaviour is bit-identical. Gate:
   text unchanged, no timing claim.
2. **Merge on non-index layers.** In `decode_step`, when `!index_source(il)` and
   taps are off: create one cb, call `encode_project_into`, then
   `encode_attn_out_into` with `heads_from`, commit once, wait once. Everything
   else (router inside stage 2, MoE as today) unchanged. Gate: byte-identical
   text and `v41_kernel_census.py` unchanged (same kernels), while
   `v41_census_check.py` must show the command-buffer count drop.
3. **Measure.** The census's drain column and the step median decide whether the
   merge is worth keeping. The no-wait result says the wait alone is not; this
   test says whether the commit is.
4. **Only then** consider the MoE: `x_dev` plus a device slot map, which is
   `docs/MOE_HYBRID_PLAN.md` and a much larger change.

## Why not the other order

Doing the MoE first means building the slot map before knowing whether merging
pays at all. Stages 1+2 are the cheap test of the merge hypothesis, and their
failure would be informative (the drain is then neither wait nor commit, and the
45 ms is something else, most likely queue latency the host cannot remove).

## Gates while the machine is volatile

Structurally, the kernel census must not change (same kernels, fewer buffers) and
the served census must record the buffer count. Correctness is the byte-identical
fixture on both readers. Timing is quoted only when two consecutive probes read
under 150 s, per the campaign's frozen-sampling rule.
