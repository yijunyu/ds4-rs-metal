# Round 9 - the CPU prefill's floor

Written 2026-12-10, before the 32-token measurement.
No engine change. The round does not add a lever; it prices the one the plan has been assuming
away: the frozen protocol's **1019-token prefill** on the reference session. Round 6 already
measured the steady decode step at 3,848,604,192 B of expert reads with the dense weights resident;
a prefill pays that stream once per prompt token. The question is whether any CPU session can
finish the protocol inside a served request at all, before the Metal port is priced as the only
route.

## What was read before predicting

- `flashrsi/inkling2-stream/sim.json`, attempts 4-8: the session's per-step expert stream is
  3,848,601,600 B; the dense arm is 5,318,291,232 B once; the embedding row is 2,592 B per token.
- The round-8 trace: 133 positions, the same router stream the prefill would use at its first 133
  tokens; the prefill continues to 1019.
- The round-3 record: the single-stream drive reads 244 MB/s and the five-shard set is
  190,584,243,104 B, larger than the host's RAM, so the prefill cannot be a page-cache walk.
- `PORT-PLAN.md` M2: the frozen reader is the only KPI, and the CPU reference cannot finish its
  protocol; this round puts a number on "cannot".

## Prediction - flat, 0.000

**W1.** A full pass over the 32-token prefix (the 5-token prompt plus the first 27 greedy tokens of
the round-8 chain) reads **126-133 GB**:
$5{,}318{,}291{,}232 + 32 \times 3{,}848{,}601{,}600 + 32 \times 2{,}592 \approx 128.5$ GB, plus the
per-token router and bias (about 0.6 GB).

**W2.** The 1019-token prefill's logical expert read is
$1019 \times 3{,}848{,}601{,}600 + 5{,}318{,}291{,}232 \approx 3.93$ TB. At the measured single-stream
drive rate of 244 MB/s that is **4.4-4.5 h**; at the 32-token run's own byte rate it is still
**at least one hour**. The witness is the extrapolated lower bound being at least one hour, which
is far beyond the reader's request budget.

**W3.** The frozen reader still returns 0.000 with exit 0, because the served arm refuses at load.

The direction stays **flat**: the KPI is 0.000 before and after, and this round names why the CPU
path cannot move it, not a lever that would. The next lever is the Metal port, which the plan's M3
band has been implicitly assuming.

## Falsifiers

- **F1** the 32-token prefill's bytes fall outside 126-133 GB (a mis-charged tensor, or a full
  pass that does not pay the stream per token);
- **F2** the extrapolated 1019-token lower bound is below one hour (the CPU path is then not ruled
  out by cost alone, and the Metal port's urgency is overstated);
- **F3** the reader exits non-zero or returns a non-zero rate (the load refusal changed);
- **F4** the run exceeds the job budget and no 32-token byte count exists.
