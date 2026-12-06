# v41-prefill round 40 -- prediction (written and committed BEFORE sampling)

**Round 40 replaces the method, not just the candidate.**

## Why: six structural candidates, six near-zeros

| candidate | how it died | cost |
|---|---|---|
| I/O duty cycle | measured, ~18-38% at most | ~10 rounds |
| expert pool fill | measured 23.1 s = 3.9% | 1 round |
| prefetch join | measured 0.0 s | 1 round |
| pool mutex | measured 0.0 s | 1 round |
| `flatten_router_output_k` | dead under a defaulted flag | 0 rounds (read) |
| `commit_wait_read_multi` + pair loop | inside `DS4_MMID_MAP0_CHECK`, default off | 0 rounds (read) |

The last two were **my own pre-registered round 40**, written an hour earlier with
confident arithmetic, and wrong in every particular. The guard that caught them was
the requirement I had registered myself -- *check for a gating flag before putting a
clock on it* -- and it fired twice in one turn, at the price of minutes of reading
instead of two 20-minute runs.

**Six structural candidates measuring ~0 is not a run of bad luck; it is the signal
that reading the code to guess the hotspot has stopped working here.** The engine's
host time is repeatedly not where the structure suggests.

## The method change

`sample <pid>` gives the main thread's call tree directly. **No code change, no
rebuild, no round spent on a wrong candidate.** This should have been round 35.

## Prediction

Predicting the **shape** first, because a name is the thing I have been wrong about
six times, and the shape is what decides the next move either way.

- primary metric: the share of main-thread samples under the single hottest symbol.
  magnitude **0.50**, band 0.35-1.00. A host cost of 258 s against 1,330 dispatches
  -- ~194 ms around each -- should be concentrated, not diffuse.
- named guess, ranked, registered so it can be wrong:
  1. **Metal no-copy buffer creation / residency** for the per-expert slices
     (`raw_expert` -> `cached_q8_0_raw_buffer`). A prior measurement in this
     codebase already found a no-copy MTLBuffer over file-backed memory slow for
     GPU reads.
  2. **CPU dequant** of expert weights. A sibling path's known cost: removing the
     CPU dequant of down experts was worth ~70 ms a step.
  3. command-buffer / encoder management.
- falsifiers, meanings fixed now:
  - **no symbol above 0.20, samples spread across many frames**: the cost is
    diffuse, there is no hotspot to fix, and the target becomes the algorithm --
    how much work the mm_id path does per layer -- rather than any one function.
  - **the hottest symbol is a wait/idle frame** (`__psynch_cvwait`,
    `semaphore_wait`, `mach_msg2_trap`): the main thread is blocked after all, on
    something none of the four clocks covered, and the sample names it directly.
  - **the hottest symbol is in neither of my two named guesses**: expected, on this
    campaign's record. The prediction that matters is the concentration, not the
    name.
- not claimed: that a hotspot implies a fix. Finding where the time is does not
  make it removable, and this campaign's target was already re-based once.
