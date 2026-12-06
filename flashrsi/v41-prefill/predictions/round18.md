# v41-prefill round 18 -- prediction (written before measuring, 2026-12-06 11:25Z)

## Cause (from round 17)
Measured: the server binds at 360 s under the benchmark's own environment, and
`bench/v41_served_bench.py:48` waits 300. The reader was raising on its own
instrument, not on the engine. The file already carries the pattern for this --
`HTTP_TIMEOUT = float(os.environ.get("DS4_V41_HTTP_TIMEOUT", "3600"))`, raised
once before for the same class of reason, with the measurement in its comment.

## Action
One harness edit, in that pattern: give the bind wait an env-overridable
default, `DS4_V41_BIND_TIMEOUT`, defaulting to 900 s -- margin over the measured
360 s, and the value round 12's working end-to-end driver already used -- with
the measurement recorded in the comment beside it. Then read the KPI on the
frozen benchmark with `DS4_MXFP4_MM_ID=1`, the flag still opt-in.

## Prediction
- The reader returns a number instead of raising.
- "+250" ms/token saved off 556. Round 12 measured the chunked request at
  414.5 s for prefill + 32 decode against the per-token 1779.6 s, putting
  prefill near 306 ms/token.
- falsifiers, in order of what each would mean:
  - the reader prints over +500 (prefill under ~56 ms/token). That is NOT a win
    to bank: it means the reader's `ms[-1]` caught a KV-REUSED prefill rather
    than a fresh one -- the server logs `reusable=100.0% would_prefill=0` for a
    second request on the same prompt -- and the reader, not the engine, must be
    fixed before any number from it counts.
  - the reader prints under +150: the chunked path's end-to-end win does not
    survive the reader's own protocol, and round 12's 414.5 s was page-cache
    luck.
  - the round times out at the 3000 s cap, or the server still fails to bind:
    the bind time is not stable at 360 s and the default needs more margin.
