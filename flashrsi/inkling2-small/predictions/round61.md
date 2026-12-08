# Round 61 prediction — the positive control, and the trap that would void it

## Why a control, and why now

When the 190.6 GB lands there will have been **no run of this binary against any model on
this host**. Today's own lesson is that a control validates the pipeline rather than the
question — and right now there is not even the pipeline control. A rate taken with no prior
known-good rate on the same machine is a number with nothing to compare its sanity against.

It also closes the one unknown standing between the measured bandwidth and a prediction for
the KPI: **what fraction of this host's memcpy bandwidth does llama.cpp actually achieve.**

## THE TRAP, named before choosing the model

**This host's L3 is 560 MiB.** A control model of half a gigabyte would sit almost entirely
in last-level cache, and its tok/s would measure **cache bandwidth, not memory bandwidth** —
the exact shape of `self-flushing-metric-is-the-cache-robust-one`, where a metric that fits in
RAM measured cache history and read 58% against a true 2.2%.

A sub-gigabyte control would therefore produce a **flatteringly high** achieved-bandwidth
fraction and make the 6.49 prediction look safer than it is. So the control must be **≥ 4 GB**,
comfortably out of a 560 MiB L3, even though that costs ~16 min of the transfer's 5 MB/s
against a 6.4 h remainder.

A dense model is required, not an MoE: for a dense model bytes-per-token ≈ file size, so
`achieved_BW = tok/s × file_size` with no routing fraction to estimate.

## P1 — achieved fraction of memcpy bandwidth

**Prediction: 0.35–0.75 of the memcpy figure at the same thread count.** Basis: a batch-1
decode is a sequence of matvecs, each a streaming read of the weights with little reuse, so it
should approach copy bandwidth but pay dequantisation and per-layer synchronisation.

- **F1a** fraction in 0.35–0.75 → the bandwidth bound is a usable predictor, and the KPI
  prediction follows from arithmetic rather than hope.
- **F1b** fraction > 0.9 → suspect the control fits in cache after all; re-check against L3
  before believing it.
- **F1c** fraction < 0.15 → decode on this host is **not** bandwidth-shaped, the 8.55–47.4
  tok/s ceiling is irrelevant, and the transfer's value rests on an untested assumption.

## P2 — the KPI prediction this control licenses

With `f` the measured fraction and the 80-thread peak of 182.3 GB/s:

`predicted Inkling-2-Small tok/s = f × 182.3 / 3.8486`

| f | predicted tok/s | vs target 6.49 |
|---|---|---|
| 0.15 | 7.1 | just over |
| 0.35 | 16.6 | 2.6x |
| 0.55 | 26.1 | 4.0x |
| 0.75 | 35.5 | 5.5x |

**So the target survives even the pessimistic end of the band**, which is why F1c — the branch
where decode is not bandwidth-shaped at all — is the only one that threatens it. That is the
branch to look for rather than the one to confirm
(`attack-your-own-favoured-hypothesis`).

## P3 — the MoE correction, stated now so it cannot be invented later

Inkling-2-Small is an **MoE**: 3.8486 GB is the *active expert* bytes per token, already
measured, not the file size. A dense control gives `f` for a dense matvec; an MoE decode adds
per-token expert **gather** with worse locality. **Prediction: the MoE pays a further 0.6–0.9
multiplier on `f`.** Even at 0.6 × 0.15 the floor is 4.3 tok/s, which is **below** the target —
so the pessimistic corner is `f` low AND the gather penalty high, and that corner is the one
the eventual measurement must be allowed to find.

## What this round cannot settle

The real rate. A dense 7B control measures the host and the engine, not this model. It converts
the bandwidth ceiling from arithmetic into a prediction with a measured coefficient, and that
is all it does.

## Instrument discipline

- the control's size is checked **against the 560 MiB L3** before the number is believed;
- `llama-bench`'s thread count is stated with every figure (`one-process-is-not-a-rate`);
- the run is pinned to **one socket**, since 160 threads measured 23% slower than 80;
- `common_fit_params` must not be left to size itself — it is not neutral for a rate;
- the transfer's rate is re-measured after, so the control's download does not pay for itself
  in lost download without being noticed.

---

# Addendum, written BEFORE measuring — the two streams may be beating the "ceiling"

The control's download is running beside the model transfer, and the transfer's **average**
rate fell only from 4.850 to 4.766 MB/s while the control took 1.51 GB. If both are moving at
once, their sum is above the **~5.4 MB/s shared ceiling** this campaign recorded, and above the
earlier conclusion that **"parallelism buys 1%"** (1 stream 5.375, 2 streams 5.197, 8 streams
5.45).

That earlier probe was taken at one hour, on 400 MB slices. The peer measured 1.05 single /
4.93 on 8 streams at 02:00Z — a 4.69x gain — which I resolved as *the single-stream rate moved
5.1x, not the ceiling*. **This is an unplanned natural experiment on that resolution**, and it
is free: both streams are already running.

## P4 — what the two concurrent streams sum to

**Prediction: the sum is 5.0–5.6 MB/s**, i.e. the ceiling is real and the two streams are
splitting it, with the transfer's average falling slowly only because an average over 3.4 h is
slow to move. Confidence ~0.6.

- **F4a** sum within 5.0–5.6 → the ceiling is a **host/path** limit; the control is being paid
  for out of the transfer's bandwidth, exactly as assumed, and the ETA should be re-derived.
- **F4b** sum > 6.5 → **the ceiling is PER-CONNECTION, not shared**, the "parallelism buys 1%"
  conclusion was wrong or hour-specific, and **the remaining transfer could be materially
  shortened by adding streams**. This would be a live, actionable finding with ~6 h left, not a
  retrospective one.
- **F4c** sum < 4.5 → the two streams are interfering worse than splitting, and the control was
  a more expensive choice than it looked.

**F4b is the branch worth looking for**, and it is the one that would cost something to miss:
if parallelism works now, every hour spent on a single stream is an hour wasted. The instrument
must read BOTH streams instantaneously over the same window, not an average — averages over
hours cannot answer a question about now.
