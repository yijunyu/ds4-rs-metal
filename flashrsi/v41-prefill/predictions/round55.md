# v41-prefill round 55 -- prediction (written before computing)

**Apply the spec's own conditional. It is the rule written for exactly this question.**

`spec.json` `target_v5_conditional`:

> *"The target stays at the demonstrated floor of 261.0 until the round-29 gate reports
> the I/O busy fraction. Only a busy fraction well under 1.0 licenses raising it again,
> and the new target would then be derived from the measured idle time, not from the
> benchmark's 740 MB/s -- the error v4 was written [to avoid]."*

**The campaign never got that busy fraction.** Round 29 read it as 17.2% from the
engine's `io busy %`, which wraps `pread_span` only -- and round 40 then found 87% of
the main thread inside `madvise`, which that instrument cannot see. So the number the
conditional waits on has existed since round 40 and was never fed back into it.

This round does not change the target. **It computes what the spec's own rule would
set**, and hands that to the user.

## Prediction

- metric: the target the conditional yields, i.e. the KPI with all non-I/O main-thread
  time removed. magnitude **+268**, band 260-275.
- derivation, stated so the arithmetic can be checked rather than trusted: the sampled
  profile's `commit_wait_gpu_us` is profiler-only (round 51), so a clean run's
  main-thread shares re-normalise over 9097 - 583 = **8,514** samples -- `madvise`
  7,923 = **93.1%**, attention 359 = 4.2%, fill 161 = 1.9%, stage wait 62 = 0.7%, misc
  9 = 0.1%. At the clean mean of 309.3 ms/token, zeroing the 6.9% that is not the read
  leaves 288.0 ms/token, a KPI of **268**.
- falsifiers, meanings fixed now:
  - **busy fraction below 0.85**: the conditional licenses a raise, there is real idle
    time, and the campaign reopens on it rather than closing.
  - **the idle-derived target lands above 324**: then the retired target was *not*
    too ambitious, and retiring it in round 28 was the error -- which would reverse
    this session's whole reading.
  - **the arithmetic lands below the demonstrated floor of 246.7**: the conditional
    would be asking for a target the engine already beats, which means it cannot be
    applied as written and the user has to set the target by judgement after all.
- not claimed: **that 268 should become the target.** The conditional says a target
  must rest on a measurement, and this is the measurement it asked for -- but 268 is
  the *ceiling* of this configuration, so adopting it means adopting a target that is
  reached only by removing every non-read microsecond, including the attention compute.
  A ceiling is a legitimate target only if someone intends to spend rounds at 4%
  granularity, which the +/-7% band cannot grade. **Whether to adopt it, and whether to
  grade such a campaign on deterministic observables instead of this KPI, is the
  user's call.**
