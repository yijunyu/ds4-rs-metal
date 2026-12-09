# Round 85 — the target was never instrument-matched, and this is the matched number

## The provenance I had never checked

`spec.json`'s `target_basis`, read today: **6.492 is DeepSeek-V4.1-Flash's single-slot
*SERVED* decode, measured on *m1u*.** Every number this campaign has produced is
**llama-bench `tg128`** on **910c**. So the headline comparison is unmatched on two axes
at once:

| | the target, 6.492 | all 27 of my measurements |
|---|---|---|
| instrument | **served** decode, through a server | **llama-bench**: no server, no sampling, no detokenisation, no HTTP |
| host | **m1u**, Apple Silicon, 128 GB | **910c**, 320-core aarch64, 2010 GB |

This is the error class I **retracted in round 76** — a standalone figure put against one
from mid-sweep — sitting at the very top of the campaign's verdict for 85 rounds, mine
included. And the direction favours me: the served path pays for sampling, detokenisation,
slot bookkeeping and HTTP that a bench number never sees, so quoting bench against served
flatters Inkling.

**The host axis is irreducible** — the model does not fit on m1u in any configuration, which
this record established in rounds 2, 4 and 5. The instrument axis is not: it can be measured.

## The instrument

There is no `llama-server` in the 910c build, so the matched instrument is **`llama-cli`**,
which does the sampling and detokenisation that `llama-bench` skips. Per-token HTTP cost over
a socket is negligible beside a ~126 ms token, so llama-cli is the close match to a served
rate — and the honest framing of the two is that **llama-bench measures the kernel while
llama-cli measures what a person actually gets.**

## Prediction

Sampling over this model's vocabulary plus detokenisation should cost a few ms on a 126 ms
token. **Predicted 7.6 tok/s at a short prompt, band [7.4, 7.8], i.e. 2–6% below the
bench 7.93.** Confidence **0.45** — I have not measured this model's vocabulary size, and a
very large vocabulary makes the sampling step cost more than I am assuming.

| outcome | reading |
|---|---|
| **F1 7.4–7.8 (2–6% down)** | the instrument gap is small, and the empty-context headline survives instrument-matching |
| **F2 below 6.7 (>15% down)** | the gap is large and the comparison was materially unfair for 85 rounds |
| **F3 below 6.49** | **the target is MISSED even at an empty context on a matched instrument.** The campaign's verdict inverts: not "met only on an empty context" but "never met on a like-for-like instrument" |
| **F4 above 7.93** | llama-bench is pessimistic, which would put the whole bench series in question |

**F3 is the branch with teeth**, and if it fires the correction is larger than round 82's.

Three standalone `llama-cli` runs, same placement (`--cpunodebind=0,1 --membind=all`, `-t 32`),
reading the reported eval rate. A matched comparison also needs the window case, so the
1024-token prompt follows if the short-prompt arm lands.
