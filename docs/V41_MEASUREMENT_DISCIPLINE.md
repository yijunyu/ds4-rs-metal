# V4.1 measurement discipline — the checks that would have caught my own errors

This file exists because the same class of error was published **three times** in one
session, and each time the gate or the second run caught it *after* the number had
been written down. It is a checklist, not an essay. Every item below is tied to the
specific measurement that failed without it.

---

## The incident this file is named after

**Row 153 published "the batched walk is 0.52x four serial steps — 1.9x faster".**
A day of reasoning followed from it before the re-run. It is wrong.

| cache | serial ms | batched ms | ratio |
|---|---|---|---|
| 72 (default) | 16604 / 15634 | 8757 / 8129 | **0.53 / 0.52** ← published |
| 48 | 1216 / 1176 | 1502 / 1417 | **1.24 / 1.20** |
| 24 | 1068 | 1187 | **1.11** |

The true sign is what row 114 had measured all along: the batched walk is **slower**.

### Root cause, exactly

`v41_batch_interleaved_cost` opens **two runners**, one per arm, so the arms can be
interleaved in one process. Each runner opens its own expert pool, sized by
`DS4_V41_EXPERT_CACHE`, default **72 slots**. That is **20.8 GiB a runner and
41.5 GiB for the pair**, on a host already holding 46.2 GB resident in `llama-server`.
Both arms paged. The serial arm paged harder — four walks' worth of submissions and
page faults against one — and that asymmetry landed entirely in the ratio.

**The absolute times said so and were in the output I read:** 16.6 s for four
positions at cache 72, against **1.2 s at cache 48**. A 14x change from a parameter
that should cost memory and nothing else is thrashing, not configuration.

### The two mistakes, separated

1. **A ratio was treated as configuration-invariant.** A ratio cancels a *constant*
   factor. It does not cancel a *load-dependent* one. Under paging, the arm that
   touches more memory is penalised more, so the penalty is not common-mode and the
   ratio reports it as if it were the effect under test.
2. **A written caveat was not applied.** Row 153's own text said: *"the absolute
   times here are two orders of magnitude above a served step, so the ratio cannot be
   assumed to transfer without measuring it there."* That sentence was correct. The
   ratio was quoted anyway. **Writing a caveat is not the same as being stopped by
   it.** If a number needs a caveat to be honest, it is not a result yet.

---

## The same class, earlier in the same session

- **Row 138** read `routed_moe`'s `by_site_bytes` column as routed copies and matched
  it to "111 slots against 110 misses". Row 148 showed the column is the **shared
  expert** (973.21 MB, asserted to the byte), and the match was a 2% coincidence
  between two unrelated quantities. Rows 139–147 carried the premise.
- **The Maxwell catalogue entry** published "the 0.172 tok/s is a floor caused by
  memory pressure; a quiet box will replace it." A quiet box measured **0.165 tok/s**
  — 4% *slower*. Doubling the headroom moved nothing, so the cause was the path, not
  the host. Retracted on the page.

All three were found by running something, never by re-reading the claim.

---

## The checklist

Run these **before** a number leaves the session.

1. **Re-run any ratio at a second setting of a parameter that should not matter.**
   Cache size, pool on/off, buffer width. If the ratio moves, it is not a property of
   the change you are testing. Cost: one extra run. This alone would have caught
   row 153, because 0.52 → 1.20 is not noise.

2. **Sanity-check absolute magnitude against a known configuration.** Before quoting
   any timing, ask what the same work takes in a configuration already trusted
   (here: a served step is 191–240 ms). A measurement that is 20–70x above that is
   measuring contention. A 10x+ swing from a parameter that only affects memory is
   thrashing.

3. **Count the memory the probe itself opens.** A probe that opens N runners
   multiplies every cache by N. State the footprint before trusting a timing; on a
   box holding 46 GB elsewhere, two 72-slot caches cannot both be resident.

4. **Check the arms differ only in the thing under test.** At cache 16 the batched
   arm silently fell back to the slab path — 24 distinct experts exceed 16 slots —
   while the serial arm kept its cache. That comparison is invalid, and it produced a
   0.95 that looked like a win. When an arm changes *path*, not just speed, the
   number is about two configurations.

5. **A counter that reads zero is a claim, not a gap.** Row 142's readback counter
   read zero twice before it was right, because three constructions of the handle
   existed and one was charged. Prefer a structural assertion over a bound —
   `readbacks == 2 * N_LAYER` — so the population cannot shrink silently.

6. **Assert a population you derived from the code, not one you enumerated.** Rows
   141–149 reasoned from "40 dependent waits" because 40 readers had been thought of.
   The walk had 80. Grep for every function matching the shape; classify mechanically
   from signatures; then assert against the structure.

7. **Build the gate before believing the change.** Both times this was done — the
   bits-differ control in the BF16 ceiling, the bit-identity gate in selective
   deferral — the gate said the change was wrong before anything was published. Both
   times the mechanism was already written and wanted to work.

---

## What to write when a number is retracted

Retract on the page, keep the wrong version visible with the evidence that refuted
it, and name the estimator. A quietly edited number teaches nothing; a retraction
with the second run beside it is the only thing that stops the next session making
the same call.
