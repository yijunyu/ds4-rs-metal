# Round 62 - put the three independent groups of the attention block in one command buffer each

Written 2026-12-15, before the measurement. Numbered 62: 61 is recorded
(`97ef279`), and no prediction file above 61 exists.

Discipline note: the edit for this round was staged earlier in the same session
span, so this file precedes the measurement but not the edit. Nothing in it was
written after a number was seen - there is no number yet.

## What round 61 established

KPI 1.033 -> 0.182. The prefill put 55 GB into the tier, the overlap with the
decode's working set measured 137 of 384 draws (35.7%), and the tier then
thrashed: 3,998 / 15,396 / 28,894 evictions over three runs, the two warm runs
gone. Three defects, named in the record:

1. the `order` deque was FIFO - a hit never moved its key to the back;
2. the prefill held 55 of the 80 GB at decode start, so the decode's effective
   capacity was 25 GB;
3. eviction returned only the evicted entry's wire share, so prefill entries
   still resident kept `mlock` budget the decode needed - round 58's
   compression signature came back (expert encoder 13.011 ms per command
   buffer).

The prefill's set and the decode's set are mostly different experts. That is a
result, not a plumbing failure, and it retires the prefill-warms-the-tier idea
for this fixture.

## The change

**Correctness first, then the lever.**

1. **Eviction is off unless the prefill is asked for.** `INKLING_PREFILL_PIN_GB`
   defaults to 0, so the round-61 thrash cannot happen by default; the tier
   returns to round 60's behaviour of refusing an insert that does not fit.
2. **A hit touches the order**, so if the prefill is ever used again the
   policy is LRU and not FIFO. Gated on `prefill_budget > 0`, because an
   8,000-entry deque scan on 337 hits a token would itself cost 2.7 M
   comparisons.
3. **The lever: `norm3`, `project4`, `clip3`.** In the decode attention block,
   the three input norms (global layers), the four projections (q, k, v, rel)
   and the three clips (q, k, rel) are pairwise independent - distinct weights,
   distinct outputs - and each currently pays a full `new_command_buffer` +
   `commit` + `wait`. Each group now shares one command buffer, one encoder and
   one commit-to-wait. Kernels are encoded exactly as `run`/`project`/`clip`
   encode them; only the grouping changes.
4. **A self-test before the prefill.** `INKLING_BATCH_SELFTEST=1` runs three
   `rms` norms twice - once as three encoders, once inside one - on fixed data
   at session construction, prints the worst relative error and panics above
   1e-6. Sharing an encoder is the only new thing done to the GPU, so it is the
   only thing that needs a numeric witness, and it is checked before the 25
   minutes of prefill rather than after.

Savings, counted off round 60's per-kernel table (48 layers, 1,236 command
buffers and 2,340 kernels per token):

| group | commits before | after | saved |
|---|---:|---:|---:|
| q, k, v, rel projections (6 dense dispatches a layer, 4 batched) | 288 | 144 | 144 |
| q, k, rel clips | 144 | 48 | 96 |
| input norms (3 on a global layer, 1 on a local one; 33 global) | 114 | 48 | 66 |
| **total** | | | **306** |

At round 59's measured 0.224 ms per commit-to-wait, 306 commits is **68.5
ms/token**.

## Predictions, with the witness that decides each

P1. **Command buffers per token fall 1,236 -> 925-935**, and **kernels stay
    2,340**: the dispatch count does not change, only how many buffers carry
    it. Witness: the `N cmd buffers, M kernels` line.

P2. **Command-buffer wait falls from 99.1 s to 88-92 s per 128 tokens**, i.e.
    by 55-90 ms/token, consistent with 306 fewer commits at 0.224 ms plus the
    work that stays. Witness: the wait table total and its `q6_matvec` head row.

P3. **The two warm runs are 815-900 and 895-965 ms**, each at least 50 ms
    faster than its round-60 counterpart (885.58 and 967.91), with 0 expert
    misses and 0 tier evictions. Witness: the per-run expert line.

P4. **The KPI is 1.04-1.14, central 1.11.** Run 1 still pays the 40 GB fill and
    stays near 4,300 ms, so the median is the slower of the two warm runs:
    967.91 - 68.5 = 899 ms would be 1.112. Witness: the frozen reader's median.

P5. **The self-test prints a worst relative error below 1e-6** and the decode
    produces 128 tokens per run. Witness: the `batch selftest` line and the
    profile lines.

## Falsifiers

- F1: **command buffers stay above 1,000.** The batching did not take - the
  local-layer branch, a helper that still routes through `run`, or a group that
  is larger than assumed. The measurement is void, not a result.
- F2: **a warm run is slower than its round-60 counterpart.** Then the three
  batched dispatches inside one encoder cost more than the commits they save,
  and the grouping is a pessimisation on this GPU.
- F3: **the self-test reports above 1e-6, or a run produces no profile.** The
  batched encoder is wrong; nothing may be reported as a rate.

## What this round cannot do

306 commits of 1,236 is a quarter of the fixed latency. The remaining 930
buffers are still one kernel each, and 208 of them are the LM head, the expert
encoder and the q6/q8 matvecs whose outputs the host reads back before it can
encode the next step. Removing those needs the intermediate values to stay on
the GPU, which is a different round.

Structure, for the reader: a token's weights are 9.167 GB and this machine
measures 36-38 GB/s, so about 4.1 tok/s is the ceiling of the current design
and 6.49 tok/s needs 59.5 GB/s, more than the box has shown. This round is
worth 7% of a target that is 6.3x away.
