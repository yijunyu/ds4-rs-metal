# Round 43 - bind the prefill's expert slices instead of copying them

Written 2026-12-14, before the code change and before the reader.

Round 42 ended with the served path bound by **prefill**, not by decode: the three
requests of one reader took 1,784.0 s, 3,145.3 s and more than 3,600 s to prefill,
the warm run's sampled slice residency fell to 13.8% (round 40: 28.7%), its slowest
token was 17,412 ms, and the third request exceeded the instrument's own per-request
timeout, so the reader exited 3 and no KPI exists.

The prefill's host term is not the GPU. In round 41 it was 1,134 s of a 1,990.8 s
prefill against 856.0 s of command-buffer wait, and round 42 reproduced the shape
(1,784.0 s wall, 871.5 s wait). That host term is the layer-major expert loader:
`prefill_batched` calls `new_buffer_with_data` for every drawn `gate_up` and `down`
slice - 13,232 slices, ~139 GB per request - so each request writes 139 GB of
anonymous pages while 69.0 GB of pinned expert copies already occupy the machine.

The decode path does not do this. Round 33 gave it `bind_slice` and measured both
arms: the copy arm cost 5.04 s per token of host memcpy against 0.25 s, for a step
of 8,170 ms against nocopy's 4,077 ms. `INKLING_EXPERT_BIND` defaults to `nocopy`
on the strength of that. **The prefill simply never consulted it.**

## The change

- `prefill_batched` binds each drawn slice with `bind_slice(..., bind)` under the
  same policy as decode (`INKLING_EXPERT_BIND`, default `nocopy`), so the prefill
  stops materialising anonymous copies and lets the GPU read the model mmap.
- A `prefill_bind_bytes` counter records the bytes bound this request, printed on
  the existing `INKLING_EXPERT_STATS` prefill line next to the slice count, so the
  139 GB claim is measured per request instead of derived.

Nothing else moves: same kernels, same dispatch counts, same numerics (the bytes
are identical - only their binding differs).

## Predictions, with the witness that decides each

P1. **The prefill's host term collapses**: prefill falls from 3,145.3 s to
     400-800 s per request, and the difference between prefill wall and its
     command-buffer wait falls from 1,870 s to <300 s. The printed bind bytes are
     ~139 GB per request.

P2. **The warm run stops paying for the copies**: run 2/3 prefill <=900 s, sampled
     slice residency >=25%, warm step 1.35-1.70 s, and the **median is
     1.35-1.70 s = 0.59-0.74 tok/s**, with 49,152 hits / 0 misses / 0 reads and
     69.0 GB pinned.

P3. **The reader completes**: exit 0 with three runs and a KPI, the first since
     round 40's 0.526.

P4. **Correctness is unchanged**: the probe's twelve positions keep rel <= 5e-5,
     cosine >= 0.999999 and equal argmax, the 1,150-row window stays <= 5e-6, and
     the frame emits the same four tokens.

## Falsifiers

- F1: prefill stays >= 1,500 s while the bind bytes say ~139 GB - the copies are
  not the host term, and the host term is something else in the layer-major path.
- F2: warm step >= 1.85 s - the KPI does not move and the memory-pressure story
  is not the one that binds the warm decode.
- F3: reader exit != 0, or any request over 3,600 s - the instrument still cannot
  produce a median.
- F4: a prefill fault (the no-copy buffers refusing to bind), a probe rel > 5e-5,
  or a different frame - the binding is wrong and the round reverts to copy.

## What this round does not claim

Not the target, and not the eight-way split's verdict: round 42's cold run
(-27% at unchanged misses) stands, but its warm comparison was void, so the split
kernel's warm value is still unmeasured and this round's reader would measure it
for the first time.
