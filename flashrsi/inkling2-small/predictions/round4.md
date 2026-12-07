# inkling2-small round 4 -- prediction (written before measuring)

The question is no longer how fast. Round 2's transcript showed the first Metal command
buffer failing with `kIOGPUCommandBufferCallbackErrorOutOfMemory`, so the question is
**whether any configuration runs this model on a 128 GB host at all**.

## The change

`--cpu-moe` keeps all MoE expert weights on the CPU. From the GGUF header the experts are
48 layers x 384 experts x 8.2 MB, about **151 GB of the 190.6 GB**, so the Metal working set
would hold only the attention, dense and embedding tensors -- roughly **39 GB**, which fits
under the 115448.73 MB the engine reports.

The experts do not fit in host RAM either (128 GB total), so they stream from USB and are
computed on the CPU. That is expected to be slow; slow is a different outcome from failing.

## Prediction

- primary, and it is binary: **it RUNS** -- no out-of-memory, and the reader returns either
  a rate or its deadline rather than exit 67.
- **a switch needs a counter proving it fired.** The transcript must show the expert tensors
  assigned to a CPU buffer. If `--cpu-moe` is accepted but moves nothing -- plausible, since
  llama.cpp matches expert tensors by name pattern and `inkling2` is a recent arch -- then a
  rerun would OOM identically and look like the change failing rather than never happening.
  **The round does not count as run until that assignment is in the transcript.**
- secondary, the rate: **+0.05 tok/s**, band **0.005-1.0**. Derivation: 3.15 GB of expert
  weights streamed per token at the 100-200 MB/s this volume gives for large reads, plus CPU
  dequantisation, is 20-30 s per token. The band is wide because the CPU matmul cost is not
  measured here at all.
- falsifiers, meanings fixed now:
  - **still out-of-memory**: then the non-expert part alone exceeds the working set, or the
    expert tensors were never moved. The counter above distinguishes those two, which is why
    it is required.
  - **rate above 1.0**: far more is resident than the capacity argument allows, so the
    capacity argument is wrong and the spec's capacity wall needs re-deriving.
  - **runs but no rate inside the deadline**: it runs and is unmeasurable, which is a
    different answer from both "runs" and "fails", and must be reported as its own outcome.
- not claimed: anything about capability. The capability arm still needs a model that runs.

## Carried into the reader before this round

The reader now **scans the transcript for engine errors while the run is in flight** and
exits 67 within seconds instead of reporting at the end. Round 2's failure was legible in
its stderr within seconds and was reported after 2h50m, because nothing read that stderr for
errors -- only for phase. Verified in both directions on real transcripts: it fires on round
2's failing log, it does not fire on the good Inkling-2-Mini log, and the success pattern
does fire on the good log.

It also does **not** kill the process on failure. A run page-faulting over USB sits in
uninterruptible wait and cannot be signalled; the reader returns and leaves it. Wait on the
artifact, never on the pid.

---

# Declared before measuring, added 16:35Z

The host is at about **16 MB free memory with 9.6 GB already swapped**, the compressor
occupies ~8.5 GB, and another lane's `glm53_token` holds 7.7 GB. Spotlight had been indexing
the 190 GB download and held 6.6 GB; that is now disabled for the volume.

So the prediction above carries a risk it did not name: it assumed the 151 GB of experts
would **stream** from USB on the CPU side. **If llama.cpp's CPU backend allocates expert
buffers instead of mmapping them, `--cpu-moe` will swap catastrophically or fail outright --
and that failure belongs to the allocator and the host's memory state, not to the model.**
If that happens, the round must say so rather than record it as "the model does not run with
experts on CPU".

Also: anything measured on this volume before 16:35Z was competing with Spotlight.
