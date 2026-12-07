# Round 1: the KPI is measurable and it measures the read SIZE, not the model

Measured 2026-12-07 while the configured run was in flight, under a granted lease.

## What was measured

| quantity | value | how |
|---|---|---|
| model's volume | `/Volumes/Data` = `/dev/disk8s1`, **Protocol: USB** | `diskutil info` |
| its throughput under the run | **~40 MB/s**, 31 KB per transfer, ~1290 IOPS | `iostat` x3 samples |
| llama-bench CPU | **1.7%** (45.85 s CPU over 45:29 wall) | `ps -o time,etime` |
| llama-bench resident | **0.0 GB** after 45 min | `ps -o rss` |
| active bytes per token | **3.15 GB** = 48 layers x 8 experts x 8.2 MB | GGUF header |

The 3.15 GB is self-consistent with the file: 384 experts x 48 layers x 8.2 MB is 151 GB,
and the model is 190.6 GB, so the experts account for the bulk of it.

## The mechanism, not just the slowness

llama.cpp mmaps the weights, so a weight access is a **page fault, serviced in ~16 KB
units**; `iostat` shows 31 KB per transfer. Over USB that is random small I/O, and it
delivers **40 MB/s**.

The retired ds4_metal engine read the same class of weights over the same kind of bus in
**4 MiB explicit regions** (33,024 of them per pass) and the retired campaign measured
**500-600 MB/s** device delivery doing it.

**Same bus, same weights, ~15x the effective bandwidth, and the only difference is the
size of a read.** That is the finding. It is a property of the access pattern, not of
Inkling-2-Small.

## What that does to the round as registered

The configured measurement is `-n 128 -r 3`, i.e. 384 tokens. At 3.15 GB per token and
40 MB/s that is **about 10 hours** -- it cannot finish inside the lease, and the number it
would eventually print would be a USB random-read rate wearing a tok/s label.

The run was NOT killed: Metal work may be in flight and killing it wedges the GPU until a
reboot. It is left to finish or to be reaped at the lease boundary.

## What this says about the host, measured not assumed

There is **no non-USB location on m1u that can hold this model**: the internal volume has
73 GiB free of 926 GiB, and both external volumes are USB. So on this host the model must
stream over USB, and the only lever on that is the read size -- which belongs to the
engine, not the model.

This sharpens the capacity wall the spec declared. The spec said 190.6 GB exceeds 128 GB of
RAM so the model cannot be resident. The measured form is stronger: **it cannot be resident
AND it cannot be on fast storage**, so every decode token pays USB latency, and how much it
pays is set by how large a read the engine issues.

## Correction to this campaign's own prediction

round1.md predicted 5.5 tok/s by scaling DeepSeek-V4.1-Flash's 6.492 by the ratio of active
bytes. The same file declared that DS4 reached 6.492 with an explicit 39.7 GB expert cache
while llama.cpp has only the page cache. **Naming a confound and then predicting as though
it were absent is not a caveat, it is an error**: the declared asymmetry should have changed
the number, and the measured mechanism is that very asymmetry, with a ~15x factor attached.

The registered falsifier "median below 3.5 means something beyond streaming bandwidth
dominates, most likely cold page-cache re-reads" is about to fire, and its stated diagnosis
is only half right: the page cache is thrashing, but the reason the thrashing costs so much
is the 16 KB fault granularity over USB.

## Not claimed

- Any tok/s figure for Inkling-2-Small. None has been measured; the engine has not printed
  one, and nothing here should be quoted as the KPI.
- That `--no-mmap` fixes it. It would issue large reads, but it also wants the weights in
  RAM, and 190.6 GB does not fit in 128 GB. Whether llama.cpp has a middle path is the next
  question, not a result.
- That Inkling-2-Small is slow. What is measured is that **this engine** on **this host**
  cannot read its weights fast enough to decode it at a usable rate.

---

# CORRECTION, same day: the 15x figure mixed two drives

The section above said the read size accounts for "~15x the effective bandwidth", comparing
**this** USB volume's 40 MB/s against the retired campaign's 500-600 MB/s on the **T7
Shield**. Those are two different drives, so that ratio contains the drive difference as
well as the granularity difference and overstates the latter.

The admissible comparison is within one volume and one run, and repeat 2's kept stderr
supplied it:

| phase | transfer size | throughput |
|---|---|---|
| model load, large sequential reads | **511 KB** | **109 MB/s** |
| generation, mmap page faults | **31 KB** | **40 MB/s** |

**So the measured granularity penalty on this volume is 2.7x, not 15x.** The mechanism
stands -- smaller reads deliver less bandwidth on this bus, and generation pays it -- but
its size is 2.7x.

This is the retired campaign's own lesson in a new costume: a cross-device reference is
inadmissible for the same reason a cross-window one was, and rounds 43-45 of that campaign
were closed on a cross-window ratio and had to be reopened. Caught here by keeping
llama-bench's stderr, which round 2 changed for an unrelated reason -- the ability to tell
loading from generating -- and which paid for itself immediately.

Also corrected: the wrapper killed at 13:12 was `leased_run.sh`, not the repeat loop.
`pgrep -f kpi5.sh | head -1` matched the launcher, whose command line *contains* the
script's path as an argument. The loop continued, and repeat 2 therefore started -- with the
short configuration, since the reader had been changed by then. That accident is what
produced the load-phase numbers above.

---

# RETRACTION, same day: both granularity figures are withdrawn

Repeat 2 reached the generation phase and **GPU utilization read 93-94%**. That is what
generating looks like on this machine. Round 1's observations -- the ones the mechanism was
built on -- were taken at **GPU 0-1%**, so they were NOT the generation phase. They were the
load.

Measured, three phases now distinguished by the GPU rather than guessed:

| phase | GPU | transfer | throughput |
|---|---|---|---|
| round 1, 45-56 min | **0-1%** | 31 KB | 40 MB/s |
| repeat 2, load | 0-1% | 480-916 KB | 109-228 MB/s |
| **repeat 2, generation** | **93-94%** | **359 KB** | **79 MB/s** |

So:

- **The "~15x granularity penalty" is withdrawn.** It compared a load-phase number against
  another drive's figure.
- **The "2.7x" correction to it is also withdrawn.** It compared round 1's load against
  repeat 2's load and called the difference granularity -- and the two loads differed in
  something else as well: during round 1 a neighbouring workload held 45-80 GB and the
  system had just written 190 GB, so **memory pressure is a live alternative explanation for
  the 31 KB transfers** and it was not ruled out.

A correction that repeats the original error in a smaller font is not a correction. Both
numbers go.

**What survives, and why:**

- `/Volumes/Data` is an APFS container whose physical store is `disk7s2`, and disk7 is a
  SABRENT USB drive. So the iostat readings were of the right device; that attribution was
  checked, not assumed.
- There is no non-USB location on this host that can hold the model (73 GiB free internally).
- ggml reports `recommendedMaxWorkingSetSize = 115448.73 MB` against a 190.6 GB model, so
  the model cannot be resident. That is measured from the engine's own output.
- Generation on this host runs at **79 MB/s of device delivery with the GPU at 93%**, which
  is the first figure here that is both phase-identified and single-source.
- Decode is bound by weight delivery rather than compute: that still holds, and the GPU
  figure sharpens it -- the GPU is busy 93% of the time it is given work, and the work
  arrives as fast as 79 MB/s allows.

**The method lesson**: the phase was identifiable the whole time, from a counter that needs
no privileges (`ioreg -c AGXAccelerator`, "Device Utilization %"). Three rounds of reasoning
rested on an unlabelled phase because that counter was not read until the question became
whether a process could be killed. Read the phase before attributing anything to it.

---

# THE RUN WAS FAILING THE WHOLE TIME: first command buffer, out of memory

llama-bench finally printed, and it did not print a rate:

```
error: Insufficient Memory (00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)
ggml_metal_graph_compute: backend is in error state from a previous command buffer failure
test_gen: failed to decode generation batch, res = -3
llama_bench: error: failed to run gen
```

**The first OOM is at log line 59, immediately after the `ggml_metal_device_init` block.**
So the very first command buffer failed. There is no successful result anywhere in the
transcript: the only line matching `avg_ts` is an earlier SyntaxError of my own.

## What this voids

- **"Generation runs at 79 MB/s with the GPU at 93%" is withdrawn.** Every GPU-active
  period I observed was failed command buffers being retried. **The generation phase never
  happened**, so no figure attributed to it means anything.
- **The GPU counter does not distinguish success from failure.** I used "GPU busy" to label
  a phase as generation, and it marked a retry loop. A phase label needs the engine's own
  statement of what it is doing, not just evidence that the device is occupied.
- Round 2's conclusion that "the smallest justifiable run yields no number in one lease" is
  **true but for the wrong reason**. It was not slowness; it was a hard failure in the first
  second of compute. Round 2's whole cost model -- warmup plus repetitions, each re-reading
  the weights -- explained a duration that was actually a retry loop.

## What the result actually is

**llama.cpp cannot run Inkling-2-Small UD-IQ2_XXS on this host as configured: the first
Metal command buffer fails with out of memory.** The engine states the reason itself,
`recommendedMaxWorkingSetSize = 115448.73 MB`, against a 190.6 GB model.

So the answer on the speed axis is not "it is slow". It is **"it does not run"**, which is a
cleaner result and a different one.

## Why the retry loop was so long, and what that cost

A failed command buffer put the backend in an error state that llama.cpp says needs the
backend recreated to recover, and the process kept retrying for **two hours and fifty
minutes** before reporting. An error in the first second was reported at the end of three
hours. That is the instrument's behaviour, not the model's, and it is why three rounds of
reasoning were spent on an interpretation of a failure.

**The cheap check that would have caught it**: read the engine's stderr for the word `error`
as soon as output appears, instead of only parsing the result at the end. Round 2 kept the
stderr -- that is why this is known at all -- but nothing looked at it for errors, only for
phase.
