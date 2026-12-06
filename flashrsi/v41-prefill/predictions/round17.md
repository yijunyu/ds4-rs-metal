# v41-prefill round 17 -- prediction (written before measuring, 2026-12-06 11:15Z)

## Cause (from round 16)
Round 16 could not read the KPI: `bench/v41_served_bench.py:48` hardcodes
`wait_ready(proc, timeout=300.0)` and the server did not print "listening on"
inside it. Twice, at the same place -- the server log (truncated per run, so it
is this run's) ends after the MXFP4 mm_id pipelines, with expert seeding at
77.9 s, and then goes quiet. The `HTTP_TIMEOUT` three lines above it was already
raised to 3600 s for exactly this class of reason; the bind wait was the one
timeout never raised. Round 12's end-to-end driver, with the same
DS4_MXFP4_MM_ID=1 and the same ctx, used a 900 s bind timeout and bound fine.

## Action
Measure the thing instead of guessing it. Start ds4-server alone under the
benchmark's own environment (DS4_V41_* as v41_coder_round.py sets them,
DS4_MXFP4_MM_ID=1, --ctx 262144, DS4_SERVER_PROFILE=1) and time how long until
"listening on", with an 1800 s cap. No harness edit this round: raising the
timeout before knowing the bind time is the guess this round exists to avoid.

## Prediction
- It binds, between 300 s and 900 s. Round 12's driver bound under a 900 s wait
  on this model with this flag, and seeding alone is 78 s of it. Then the
  harness's 300 s is simply too short and round 18's edit is to make the bind
  wait env-overridable with a 900 s default, in the pattern HTTP_TIMEOUT already
  set in that file.
- KPI: unchanged, "+0". This round reads no KPI; it measures the harness.
- falsifiers: it does not bind within 1800 s (then the server hangs under the
  benchmark's environment, which is a different and worse defect than a short
  timeout, and the next action is to bisect the benchmark's env against round
  12's driver env, which did bind); it binds under 300 s (then the two round-16
  failures had another cause and the timeout is exonerated).
