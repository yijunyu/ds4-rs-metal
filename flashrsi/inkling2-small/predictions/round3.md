# SUPERSEDED BEFORE IT RAN -- read the note at the end first

This prediction was written on the premise that round 2 was SLOW. It was not: it was failing
with an out-of-memory error on its first Metal command buffer. The reasoning below about
warmup passes and weight re-reads explains a duration that was a retry loop, so the
instrument change it proposes does not address the real obstacle -- llama-cli would hit the
same allocation. Kept unedited as the record of a prediction made on a wrong premise.

# inkling2-small round 3 -- prediction (written before measuring)

Written with the old llama-bench run still occupying the device, so no round-3 data exists.

## The change, and why it is a change of INSTRUMENT, not of goal

Round 2 asked for 8 tokens and got no number in 2h36m. The phase trace explains it:
llama-bench runs a warmup pass **and** its repetitions, and on a model that cannot be
resident **every pass re-reads the weights in full**. The observed sequence was load,
generate, re-read, generate.

`llama-cli` runs one pass. It also prints `[ Prompt: X t/s | Generation: Y t/s ]`, which is
the generation rate with the load excluded -- the quantity this KPI has wanted all along.
That parse is verified: it returned 13.6 on a real Inkling-2-Mini transcript.

So round 3 changes the reader, not the target. The KPI is still single-stream decode tok/s.

## Prediction

- primary: **the reader returns a number within 60 minutes of wall clock.** This is the
  measurability claim, and it is the thing rounds 1 and 2 both failed at.
- secondary, the rate: **+0.005 tok/s**, band **0.001-0.05**. Derivation: round 2's two
  generation phases ran about 30 and 20 minutes for at most 8 tokens each, so about 190 s
  per token. The band is wide because it is not known how many tokens those phases actually
  completed -- the run never printed, which is exactly why this is a weak derivation and is
  labelled one.
- falsifiers, meanings fixed now:
  - **no number within 60 minutes**: one pass is still too expensive, so the cost is the
    LOAD and not the repetitions, and round 2's explanation was wrong. The next step would
    then be to measure the load alone.
  - **rate above 0.05**: the per-token cost is far below what round 2's phases implied, so
    those phases were not what I took them for -- most likely they completed more tokens
    than the 8 asked, or included work I attributed to generation.
  - **rate below 0.001**: worse than 190 s per token, so the cost grows with tokens
    generated rather than being flat, which would also settle round 2's unanswered
    flat-in-n question in the negative.
- not claimed: that this will be close to the target. The target is 6.49 tok/s and the
  expected value is about 0.005. **If that holds, the campaign's answer on the speed axis is
  that this model decodes roughly a thousandfold slower than the retired engine did on its
  own model, on this host, and the reason is that it cannot be resident and cannot be on
  fast storage.** That is a finding about the host and the engine pairing, not a capability
  comparison.

## Carried forward, unchanged

- The transcript is kept, not piped away. Round 2's phase question was answerable only
  because llama-bench's stderr had been kept.
- `rc` is captured on the next statement, never after a pipe.
- The reader prints MISSING and exits non-zero rather than printing a number it did not
  measure.


---

# NOTE, written on discovering the failure

The real round 3 question is not which binary to use. It is whether ANY configuration makes
this model run on a 128 GB host. llama.cpp offers `--cpu-moe`, which keeps all MoE expert
weights on the CPU; the experts are about 151 GB of the 190.6 GB, so the Metal working set
would hold only the attention and dense parts. That is the next thing to measure, and its
prediction will be written before it is run.
