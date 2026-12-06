# v41-prefill round 16 -- prediction (written before measuring, 2026-12-06 11:05Z)

## Cause (from rounds 13-15)
Three rounds have been spent on the correctness question and none of them
measured the benchmark's own configuration. The frozen benchmark prompt is 1019
tokens and MULTI_CHUNK_SIZE is 3000, so the served chunked prefill is a SINGLE
chunk. Round 13's arbiter could not load a 156 GB model on a 137 GB box. Rounds
14-15 probed chunk=1, which the runtime calls MULTI-chunk and unvalidated, and
which faults to an all-zero COMP region at commit_every=1 and 2 alike. That
fault is real and worth its own fix, but it is not on the benchmark's path.

## What the correctness evidence actually is, and what it is not
FOR: the MXFP4 mm_id kernel matches a CPU dequant oracle at rel L2 3.4e-4
(round 11, layers 0 and 5, K=40). The per-token MXFP4 routed MoE was dead and
is fixed (round 12). Per-layer chunked-vs-per-token cosine on the real prompt is
0.97-0.99, well inside the ~0.77 that chunk_prefill_equiv.rs documents as fp32
reassociation and explicitly not a bug. End to end the chunked path reproduces
the fixture's own ground truth: the prompt is fx + fx[:2000], and chunked copies
fx[2000:] verbatim for 92 chars, then 87 more after one doubled newline.
AGAINST, and this is not resolved: round 13 measured that the verbatim-span
form of the coherence gate is passed by a KNOWN-BROKEN config too (r11
per-token, routed MoE all zero, scored 87 against the working path's 66). So
coherence is a weak gate, the first-token difference from per-token is explained
only by the documented reassociation, and no independent engine has arbitrated.
This round reads the KPI on that basis and says so; it does not claim the
chunked path is proven correct.

## Action
Read the KPI on the frozen benchmark with the chunked MXFP4 path on:
`DS4_MXFP4_MM_ID=1 ./flashrsi/v41-prefill/kpi_prefill_ms.sh -v`. No edit, no
default flip -- the flag stays opt-in until an independent arbiter exists.

## Prediction
- "+250" ms/token saved off 556. Round 12 measured the chunked request at
  414.5 s for prefill + 32 decode against the per-token 1779.6 s; subtracting a
  decode at the measured per-token rate puts prefill near 306 ms/token, so the
  reader should print roughly +250.
- falsifiers: the reader prints under +150 (then the chunked path's end-to-end
  win does not survive the reader's own protocol and the 414.5 s figure was
  page-cache luck); the round times out at the 3000 s cap; the reader raises
  because no ds4-profile prefill line appears.
