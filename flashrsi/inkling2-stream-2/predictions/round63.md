# Round 63 - put the expert tier inside the wire budget, so no expert read comes from swap

Written 2026-12-15, before the run. Numbered 63: 62 is recorded (`39f2aa8`),
and no prediction file above 62 exists.

## The cause, measured in service

Round 62's run 3 ended with this line:

```
expert cache 49152 hits, 0 misses (100.0% hit) over 49152 draws,
  0 slice reads asked for, 0 evictions, 72.4 of 80.0 GB pinned;
tier 60.0 of 60.0 GB wired (0 mlock failures),
  tier pages OS-resident 100.0% of 193572 wired and 38.5% of 12852 unwired
```

and the host at that moment:

```
Pages free 4,998,708 (19.5 GB) after the server exited
swap used 24,798.19 of 25,600.00 MB, free 801.81 MB
```

The tier is 72.4 GB against a wire budget of 60.0 GB, so 12.4 GB of it is
outside `mlock`. Of those unwired pages **38.5% are OS-resident**, i.e. 61.5%
of them are not in RAM at all: with 800 MB of swap free they have been written
out. Every expert draw that lands in that 12.4 GB is then served partly from
the swap device.

That is the shape of the largest row in the token. The expert encoder reads
3.849 GB a token and takes 236 ms of a 797 ms wait - **16.3 GB/s**, where the
same eight-distinct-buffers-in-one-command-buffer pattern measures 36-38 GB/s
in `expert_matvec_bench` with no ballast. 12.4/72.4 = 17% of draws are subject
to it, and a swap read is one to two orders slower than a wired read, which is
enough to halve the row's mean.

Round 58 raised the wire budget to 60 GB and measured 100% wired pages. What
it could not do is wire the *whole* tier, because this host has no room: the
engine's footprint is 84 GB, and the expert union is 76.7 GB.

## The change

No code. One env var:

```
INKLING_EXPERT_PIN_GB=60   (was 80)
INKLING_WIRE_GB=60         (unchanged)
```

The tier budget and the wire budget are now equal, so **every** admitted entry
is wired and there is nothing left to swap. Eviction stays off
(`INKLING_PREFILL_PIN_GB` unset), so the tier fills to 60 GB in first-seen
order and then refuses inserts; the draws it does not hold are served from the
model file's mapping, which is clean, evictable page cache rather than
anonymous swapped memory.

This is a single-variable change against round 62: the tier is 12.4 GB smaller
and 100% wired instead of 83% wired.

## Predictions, with the witness that decides each

P1. **The stat line reads `tier 60.0 of 60.0 GB wired (0 mlock failures)` with
    NO unwired pages at all** - round 62 shows `193,572 wired and 12,852
    unwired`. Witness: the tier residency clause.

P2. **The expert row falls from 236 ms/token (4.910 ms a buffer) to 130-200 ms
    (2.7-4.2 ms a buffer).** Witness: the `expert encoder (per token-layer)`
    row of the wait table.

P3. **Expert misses rise from 0 to 640-5,120 a run (5-40 a token)**, because a
    60 GB first-seen tier covers about 78% of the 76.7 GB union. Witness: the
    `N hits, M misses` clause. A miss here is a mapped-file read, not an
    eviction - `0 evictions` must stay.

P4. **The warm runs land at 860-930 ms and the median at 870-940, KPI
    1.06-1.15.** Witness: the frozen reader's median.

## Falsifiers

- F1: **mlock failures above 0, or unwired pages still present.** The 60 GB
  budget does not actually fit this host and the experiment is void, not a
  result.
- F2: **expert misses above 60 a token (7,680 a run).** A first-seen 60 GB
  tier is then a poor approximation of the hot set: the expert working set
  does not fit in RAM on this machine and the row cannot be fixed by caching.
  That would be the finding, and it retires this thread.
- F3: **the expert row stays at or above 236 ms/token.** Residency was not the
  cause of 16.3 GB/s and the gap to 36 is the kernel's own shape.

## What this round cannot do

It does not touch the dense rows - q6_matvec_x8 141 ms, router 69, conv_taps 63,
mix_weights 44, rms 38 - nor the 980 command buffers. If it works it is worth
40-100 ms of a 954 ms token. The row that this round *cannot* reach, and the
one that decides whether 4.1 tok/s is reachable at all, is the dense
`q6_matvec_x8` at 24.9 GB/s against the same 36-38 ceiling.
