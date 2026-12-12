# Note - independent replication of round 18 (the stateful session)

2026-12-12. While preparing the session round I wrote a prediction for it and ran
`--metal-session`; the same round (cause 2, round 18) was recorded by the parallel
lane before mine could be. This is the replication, so the round is not recorded
twice.

Run: 12 tokens 100,200,...,1200, the probe's session mode.

- per position: rel 1.016e-6 .. 2.856e-6 (abs 2.670e-5 .. 7.153e-5 of |logit|max
  25.0-27.9), cosine 1.000000000, argmax equal at all 12 positions.
- anchors 0/5/11 vs the full pass: rel 1.016e-6 / 2.004e-6 / 1.277e-6, cosine
  1.0, argmax equal.
- window test: global 1030 rows rel 1.516e-6, sliding 1024 rows rel 1.427e-6 -
  identical to the recorded round's numbers, as the synthetic input is fixed.
- timing: 141.898 s total, 11.825 s/token; per-step 27.748 s (pos 0) falling to
  5.932 s (pos 10), i.e. warm-up dominates the first steps. The recorded run
  reported 4.408 s/token GPU time, 189.32 s wall. Both are host-orchestrated
  probe times, not a served rate; the 2.7x spread is host load, and neither
  should be read as a decode rate.
- the working tree carried the uncommitted `inkling2_msl` module move (a
  behaviour-neutral import refactor) during this run; the probe binary built
  from it.

The session code and its witnesses hold on an independent run; no record change
is proposed.
