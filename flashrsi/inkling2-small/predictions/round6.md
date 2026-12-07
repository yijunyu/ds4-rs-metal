# inkling2-small round 6 -- prediction (written before measuring)

Written while another lane holds the GPU at 93%, so no round-6 data exists.

## Why this round exists, and what it is NOT

Round 5 closed every llama.cpp configuration for Inkling-2-Small on this host by arithmetic.
So the campaign measures the Inkling-2 model that **does** run here, Inkling-2-Mini (8.1 GB),
on the capability axis.

**This does not answer the original question.** The original question was whether
Inkling-2-**Small** is as capable as the retired DeepSeek-V4.1-Flash. Mini is a different
model. What this round answers is the practical question behind it: **is the Inkling-2 that
can actually be run on this machine as capable as the one that was retired?** The record must
not let the second answer stand in for the first.

## What changed since the earlier Mini run

The earlier run scored 19 pass, 0 fail, 1 error at an n_predict of 1536, and the error was
`fp1`, a false-premise task that exhausted its thinking budget. The budget is now 4096,
justified by that measurement. Nothing else about the task set changed: it is the same fixed
20 tasks, sha256 `a3d7808f109ce936a8017f2b48ca4f98c35f89647f014292efa39df104cf73ab`, with all
20 checkers verified.

## Prediction

- primary: **20 of 20 pass, 0 errors.** The one error was a budget shortfall and the budget
  is now 2.7x larger.
- secondary: **0 wrong answers**, as in the earlier run. A thinking model that reaches an
  answer on this set got every one right.
- falsifiers, meanings fixed now:
  - **fp1 now FAILS rather than errors**: that is a real capability gap, found only by giving
    the model room to finish. It would be the most informative outcome of the round and must
    be reported as a finding, not as a regression.
  - **any task still errors at 4096**: the budget reasoning was wrong, and the right response
    is to measure how many tokens that task actually wants rather than to raise the number
    again by guess.
  - **fewer than 19 pass**: something other than the budget changed between the runs, and the
    round must find it before any score is quoted -- the runner was edited twice since.
- not claimed: the comparison. The DeepSeek-V4.1-Flash arm has not been run, so no "as
  capable as" statement is available from this round. One arm is one arm.

## Carried, unchanged

- Errors are scored `error`, never a silent pass or fail. That distinction is what turned
  the earlier 19/20 into a budget finding instead of a false capability claim.
- The checkers are deterministic; no model grades another model.
