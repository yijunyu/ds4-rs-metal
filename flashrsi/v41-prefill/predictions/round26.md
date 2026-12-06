# v41-prefill round 26 -- prediction (written before measuring, 2026-12-06)

Candidate (c): all expert-read threads share ONE file descriptor.

## The structural fact

    static GGUF_SRC: std::sync::RwLock<Vec<(usize, usize, std::fs::File)>>

One `File`, hence one fd, per registered span, process-global. `pread_span`
takes a shared read lock, pulls that fd out and calls `libc::pread` on it. So the
~32 threads `ensure` spawns per chunk all issue their reads against the SAME
descriptor.

My synthetic benchmark in rounds 21-22 used ONE FD PER THREAD and reached
740 MB/s on the expert access pattern. The engine shares one and reaches 480.
That is a 1.54x gap with a named structural difference -- which makes it a
difference, not yet a cause. This round turns it into one or kills it.

## Design

`DS4_EXPERT_FD_PER_THREAD=1`, default OFF so nothing changes unless it is set.
With it on, `pread_span` uses a THREAD-LOCAL descriptor: on a thread's first read
against a span it recovers the path from the existing fd with `fcntl(F_GETPATH)`
and opens its own read-only fd, then reuses it. `dup()` would not do -- it shares
the file description, which is the thing suspected of serialising.

Measured on SEEDING TIME at the 40 GB default, arms A(shared)/B(per-thread)/A,
one build, flag flipped, each arm stopped after the bind line under the drain
rule. The family to beat is 74.9 / 76.5 / 84.8 s, mean 78.7 s = 508 MB/s.

## Prediction

- metric: seeding seconds at the 40 GB default. direction DOWN.
- magnitude **-25** seconds: if the shared fd is the whole gap, 40 GB at
  740 MB/s is 54 s against the 78.7 s mean. Realised band -15 to -30.
- units declared, because I got this wrong twice: magnitude and delta are both
  CHANGES in seconds here, not levels. Round 24 recorded magnitude +0.95 as a
  level and delta +0.05 as a difference, and crsi correctly called it a
  magnitude_miss on units alone. Rule for this campaign from here: a level round
  records both as levels, a change round records both as changes.
- falsifiers, in order of what each would mean:
  - seeding unchanged within the family's +-6%: the shared fd is NOT the
    bottleneck. Candidate (b) takes over -- device to page cache to MTLBuffer --
    and the 740-vs-480 gap has to come from the transit or the destination.
  - seeding improves by less than 10%: partial. The fd contributes without being
    the gap, and (b) still has to be measured.
  - seeding gets WORSE: `F_GETPATH` plus an `open` per thread per span costs
    more than the contention it removes. That is a real answer about this
    platform, not a failed experiment.
  - **the counter moves off `taken=8901 declined=0`**: the per-thread fd broke
    the span lookup, so the reads are falling back. The arm is then INVALID, not
    a negative result -- an experiment that silently disarms the path it means to
    measure is the exact failure the counter's own comment in this file was
    written to prevent.
  - the generated text changes by a byte: reading the same offsets through a
    different descriptor must be byte-identical. Any change is a correctness
    stop and voids the edit, not a speed trade.
- not claimed in advance: that (c) and (b) are separable by this round alone.
  They are being tested ONE VARIABLE AT A TIME on purpose -- per-thread fd here,
  `F_NOCACHE` next -- because a single edit doing both could not attribute the
  1.54x to either.

---

## RETRACTED 2026-12-06, same day, before it was measured

Withdrawn, and kept here rather than deleted: a prediction that was made and
then invalidated is part of the record, and removing the file would hide that
the reasoning below was ever relied on.

Round 25's first arm -- same binary, same flag value, same 39.7 GB, run two
minutes after round 24 -- seeded in **43.2 s**, against a family of 74.9 / 76.5 /
84.8 s. That is 919 MB/s where the family gives 519. The only difference is that
round 24 had just warmed the page cache.

**What that refutes.** Those 39.7 GB passed through `libc::pread` on the ONE
shared descriptor, from ~32 threads, into an `MTLBuffer`'s `contents()` -- the
exact machinery this round blamed. Whatever fraction came from cache rather than
the device, the machinery demonstrably moved 39.7 GB in 43.2 s, so it is not
capped at 508 MB/s by its own structure. The inference "per-thread fds will
recover the 740 MB/s my benchmark reached" has lost its premise, and with it the
-25 s magnitude. Candidate (d), the `MTLBuffer` destination, falls to the same
reading for the same reason.

**What it does NOT refute, and this matters.** A narrower form of (c) survives
and would look EXACTLY like this. If a per-read lock is held for the duration of
the I/O -- a vnode lock around `pread`, say -- then its hold time tracks the read
latency: microseconds on a cache hit, ~7 ms on a 4.46 MB device read. Such a
lock is invisible warm and binding cold, which is precisely the pattern observed.
So "the shared fd costs nothing" is NOT established; only "the shared fd does not
cap the warm path" is. A later round may test the narrow form, but it must be
measured COLD, and it must predict the mechanism rather than reuse the 740 MB/s
number.

**And the design flaw that produced this.** Round 25 asserted seeding time was a
clean pure-I/O metric. It is not: consecutive arms warm the page cache for each
other. That is the same failure that killed round 22's third design -- the cold
population is consumed as the series runs -- and I did not carry it across when
writing round 25, which is the more useful lesson than either number. Note also
that round 25's pre-registered discard rule was written for a COLD first arm;
here the first arm is WARM, so the rule's letter does not cover the case and is
not being stretched to fit it after the fact.
