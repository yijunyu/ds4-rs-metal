# inkling2-small round 1 -- prediction (written before measuring, and before the
# weights finished downloading)

Written while the chip was held by another lane's `glm53_block0` (45 GB), so nothing
about the subject has been observed. Everything below is derived from the GGUF header
in shard 1, the 11.4 MiB metadata shard, which was already on disk.

## What the metadata says

| | Inkling-2-Small UD-IQ2_XXS | retired DeepSeek-V4.1-Flash |
|---|---|---|
| layers | **48** | 43 |
| experts | **384, top-8 per token** (2.08%) | 256, top-6 (2.34%) |
| embd / expert_ff | 4608 / 2304 | — |
| attention | 48 heads / 8 KV (GQA 6:1) | — |
| context | **1,048,576** | 262,144 |
| total bytes | 190.6 GB | 156 GB (145 GiB) |
| **active bytes per token** | **~4.0 GB** | **~3.4 GB** |

So the "31% more to stream" figure in the spec's capacity-wall note is right about the
WHOLE model and wrong about decode. **Decode reads the active experts, not the model:
8 of 384 against 6 of 256 is ~4.0 GB against ~3.4 GB, about 17% more.** The spec's
figure stands as written for a prefill pass; this corrects it for decode.

## Declared before measuring: the two arms do not cache the same way

DeepSeek-V4.1-Flash reached 6.492 tok/s with an **explicit SSD expert cache** on a
39.7 GB budget. llama.cpp has no such thing: it mmaps the model and relies on the OS
page cache, and 190.6 GB of weights against 128 GB of RAM will thrash it. **So this
KPI measures engine-and-model, not the model alone**, and that is a limit of the
comparison, not a detail. Round 65 of the retired campaign also measured that a
streaming run leaves nothing resident after ~10-12 minutes, so no warm-cache credit
should be expected between repeats.

## Prediction

- metric: **median decode tok/s over five repeats**. magnitude **+5.5**, band
  **3.5-7.5**.
- derivation, so it can be checked rather than believed: 6.492 x (3.4 / 4.0) = 5.5,
  i.e. pure streaming-bandwidth scaling by active bytes per token. The band is wide
  because the cache mechanisms differ and no band has been measured here yet.
- deciding secondary: **relative spread over the five repeats**, predicted **+0.12**,
  band 0.03-0.30. The retired campaign's KPI carried +/-7-8.5%, i.e. a spread near
  0.15, and the spec forbids assuming anything tighter.
- falsifiers, meanings fixed now:
  - **median above 6.49**: Small BEATS the retired model's measured decode on this
    host, the user's expectation holds on the speed axis, and my active-bytes
    reasoning is wrong -- which would mean either the ratio or the
    bandwidth-bound premise is wrong, and the next round must say which.
  - **median below 3.5**: worse than streaming bandwidth alone predicts, so something
    else dominates -- most likely that llama.cpp re-reads cold through the page cache
    where DS4's explicit expert cache did not.
  - **spread above 0.30**: the KPI is not yet a number and no comparison may be drawn
    from it; more repeats before anything else.
  - **any repeat differing from the median by more than the band while the others
    agree**: a single outlier is reported, not averaged away. The retired campaign's
    round 58 found two tight modes 13.9% apart that a mean would have hidden.
- not claimed: that this measures capability. That is the other axis, its task set is
  fixed and its checkers verified, and its runner's reply-extraction is still
  unverified against a real transcript.
