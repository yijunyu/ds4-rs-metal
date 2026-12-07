# v41-prefill round 49 -- prediction (written before measuring)

**The target IS the read floor. So the only lever left is the 13% that is not the read.**

## The arithmetic that reframes the goal

| | |
|---|---|
| target +324 | 232.6 ms a token = **236.4 s** |
| the expert read alone | **237 s** (147.06 GB at 0.62 GB/s) |

They differ by **0.6 s**. The target is not an arbitrary number above the ceiling --
**it is the device floor.** Reaching it means removing *all* engine time above the
read, which rounds 43-45 showed cannot itself be made faster or smaller.

So the entire remaining lever space is the **60-92 s** of non-read time, and round
40's sampling profile already measured its share: `madvise` took **87%** of the main
thread's prefill samples, leaving **13%**, about 1,174 of 9,097.

**This round spends no new run.** The sample is already on disk; I never read its
non-madvise frames.

## Prediction

- metric: share of main-thread samples under the single largest **non-`madvise`**
  frame. magnitude **+0.06**, band 0.02-0.11.
- named guess, ranked, registered so it can be wrong: **`iokit_user_client_trap`**
  (Metal dispatch/submission) first, `_platform_memmove` second, Metal buffer
  creation third. The all-thread top-of-stack list from round 40 showed
  `iokit_user_client_trap` at 807 samples, which is why it leads -- but that list
  pooled every thread, so attributing it to the main thread is exactly the kind of
  step this campaign has been burnt by, and it is a guess until the subtree says so.
- falsifiers, meanings fixed now:
  - **no non-madvise frame above 0.03**: the remaining 13% is diffuse, there is no
    second hotspot, and the target is unreachable by any single fix -- the honest
    report then is that prefill is within ~13% of its device floor and the campaign
    has no lever left.
  - **the largest is a wait frame** (`semaphore_wait_trap`, `__psynch_cvwait`): the
    main thread is blocked on something besides the read, which would be the first
    new mechanism since round 40.
  - **the largest exceeds 0.11**: my 87/13 split is wrong, which would mean the
    madvise share and the remainder were read off different denominators -- check
    both against the same subtree total before believing either.
- not claimed: that removing it reaches the target. 13% of a 330 s prefill is ~43 s,
  and the target needs the *whole* 60-92 s gone. **Even a complete win on this frame
  leaves the target short**, so this round sizes the last lever rather than promising
  it.
