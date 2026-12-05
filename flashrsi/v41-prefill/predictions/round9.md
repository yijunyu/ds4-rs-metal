# v41-prefill round 9 -- prediction (written before measurement, 2026-12-05 20:10Z)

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
