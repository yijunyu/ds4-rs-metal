# v41-prefill round 10 (drafted as round 9; omp recorded its own round 9 at 20:37Z) -- prediction (written before measurement, 2026-12-05 20:10Z)

## Cause
Round 8's stage table put the instrumented encoder stages at 438 ms, 0.09% of
the ~400-480 s prefill: the wall is the expert streaming under the prefill, not
the kernels. The coder round pins DS4_V41_SLAB_PREAD=0, so every expert slab
miss is a memcpy that faults cold mmap pages one by one. The engine's own
comment (v41_bridge.rs, slab copy) records pread beating faulting cold mmap
pages by ~3x at this shape. The pread/memcpy swap was rejected only on the
decode C4 metric (v41-flash-decode round 0); it was never measured on the
prefill.

## Action
bench/v41_coder_round.py: DS4_V41_SLAB_PREAD now honours the environment,
default still "0" (the protocol is unchanged when the variable is unset).
Measurement: ABBA of `--probe` (one cold warm-up prefill, 1019 tokens) with
DS4_V41_SLAB_PREAD = 0, 1, 1, 0, same model/env as kpi_prefill_ms.sh, each
log kept. The pread arm counts only if its `ds4-cost-pread:` line shows
taken > 0 and declined small; an arm with taken = 0 is unarmed, not a result.

## Prediction
- direction: up (prefill ms/token falls with pread)
- magnitude: pread arms 20-50% faster than memcpy arms on the probe prefill,
  i.e. from ~400 ms/token to ~200-320; in KPI terms +80..+200 ms/token saved
  on top of the ~155 now (reading 235-355 against target 409).
- recorded magnitude (signed, checkable -- meta review 2026-12-05: six
  earlier v41-prefill ranges like "+188..219" could not be checked): "+80",
  the floor of the band.
- falsifier: the pair difference inside the 15% drift band, or the pread
  counter showing the path declined (then the cause is not the copy).


## Observed (2026-12-05 20:39-21:26Z, lease held, DS4_V41_COST=1 on arms 2-4)

| arm | DS4_V41_SLAB_PREAD | prefill (1019 tok) |
|---|---|---|
| A1 | 0 | 629.9 s (618 ms/tok) |
| B1 | 1 | 574.5 s (564 ms/tok) |
| B2 | 1 | killed: served_bench died with SIGTERM from outside the driver |
| A2 | 0 | 634.4 s (623 ms/tok) |

Two earlier attempts at arms 2/3 lost the port to an orphaned ds4-server
from the interrupted first driver (bind retry 5/5, then exit); discarded.

THE CAUSE IS FALSIFIED STRUCTURALLY, not by the numbers. This model
(DeepSeek-V4-Flash-MXFP4.gguf) is served by the generic SSD-stream
ExpertCache (quantized_experts.rs:1451/1519/1574), which calls pread_span
UNCONDITIONALLY, armed because ds4-server sets DS4_GGUF_PATH itself
(ds4_server/src/lib.rs:245). DS4_V41_SLAB_PREAD is read only by v41_bridge,
which this model never enters (no v41/bridge line in any arm log, no
ds4-cost line even with DS4_V41_COST=1). So both arms already used pread; B1
is drift. Same for DS4_V41_EXPERT_CACHE: the server prints "69 slots/layer
x 43 layers (39.7 GB)" in every arm -- the slot count comes from
DS4_SSD_CACHE_GB (default 40), and the "96 slots" labels of rounds 5-8 are 69.

WHAT THE ROUND FOUND INSTEAD (the real cause of the per-token cost):
every arm logs
  ds4-server: prefill fault (mm_id MoE chain: unsupported quant MXFP4) -- retry 1/4 via per-token
The chunked prefill's MoE engine, encode_moe_chain_mm_qx_k_auto
(deferred.rs ~16757), maps Q8_0/Q2_K/Q4_K/IQ2_XXS to kernel_mul_mm_id_* and
bails on MXFP4; upstream moe.metal instantiates no MXFP4 mul_mm_id. The
prefill therefore runs one token at a time. Disk counter on the T7 (disk6)
across A2's prefill: 167.7 GB read in 634 s = 271 MB/s -- the whole ~156 GB
expert set once over, at ~30% of the drive's ~950 MB/s sequential rate.
A batched prefill reads each routed expert once per chunk; at full drive
bandwidth one pass over the model is ~160 s, i.e. the 150 s gate is the
drive's own floor and needs batching AND near-sequential reads.

KPI reading for the record: A-arm mean 632.1 s -> 620.3 ms/tok -> -64.3
saved. Verdict: no-effect (the knob does not reach this path).
