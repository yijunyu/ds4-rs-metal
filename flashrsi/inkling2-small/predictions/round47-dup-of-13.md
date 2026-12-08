# Round 13 -- prediction, written before the quant ladder is enumerated

**Why this round, and why it is first.** Round 12 closed path (1) by measurement: the drive
delivers 0.2223 GB/s at the engine's slice size, so a perfect streaming `inkling2` would
decode at 0.154 tok/s, 42x short of the registered 6.49. Three options remained. This round
takes the cheapest one, because if it succeeds, **no engine work is needed at all**: a
quantisation whose weights fit the host's 115.4 GB Metal working set would make the KPI
directly measurable under llama.cpp, which already runs on this machine.

That question has never been answered from the repository's actual file sizes. Round 5
closed `UD-IQ1_S` at 171.7 GB, and the campaign then reasoned about placements rather than
about the quant ladder. Nobody enumerated what quants exist.

## Metric

`smallest_inkling2_small_quant_gb` -- the byte count of the smallest published
quantisation of Inkling-2-Small, measured from the repository's file listing.

**Predicted: 171.7 GB. Band [155, 180] GB.**

Basis: the measured UD-IQ2_XXS is 190.58 GB over 184.73 GB of experts, i.e. about 2.1 bits
per expert weight once the 5.84 GB of non-expert weights are removed. `UD-IQ1_S` at 171.7 GB
implies about 1.9 bpw. To land at or under 115.4 GB the experts would have to be about
**1.16 bpw**, and llama.cpp's smallest expert-bearing quant types -- IQ1_S and IQ1_M -- do
not go there; IQ1_M is *larger* than IQ1_S, not smaller. So the ladder should bottom out
near 170 GB, roughly 1.5x above what this host can hold.

## Falsifier, and it is the whole point of the round

**If any published quant is <= 115.4 GB, this round inverts everything.** The KPI becomes
measurable with the llama.cpp build already on this host -- no streaming engine, no
transfer to 910c, no routing question -- and the campaign's stop condition, which fired on
"the model proves unloadable on this host", would have fired on an incomplete search of the
available files. That would be a fourth instance of the campaign's recurring defect: a
conclusion drawn over a narrower scope than the claim.

Secondary falsifier: if the listing shows quants this campaign never named at all (between
IQ1_S and IQ2_XXS, or a Q2_K variant), then the "every placement is closed by arithmetic"
conclusion was reached without knowing what was on the shelf, even if the arithmetic still
holds for each one.

## Derived prediction

For each quant that exists, `fits_115.4GB` -- predicted **false for every one**, and the
gap for the smallest predicted at **1.49x** (171.7 / 115.4).

## What this round does NOT do

It downloads nothing and measures no rate. A quant that fits would still need to be fetched
-- 115 GB at the 4.93 MB/s measured in round 10 is 6.5 hours, or it may already be on the
host -- and that is a later round. This round establishes only what exists and whether any
of it can be held.

## Method

Query the repository's file listing for byte counts -- not folder names, which round 9
already learned to distrust, and not a model card's claims. Cross-check the one quant whose
size is known locally (UD-IQ2_XXS, 190,584,243,104 B byte-verified) against what the
listing reports for it, so a listing that disagrees with the disk is caught before any of
its other numbers are used.

---

# RENUMBERED 13 -> 47, and this round was REDUNDANT

Written at 10:09 on 2026-12-08 as "round 13". It was not round 13: the parallel session had
already recorded rounds 13 through 46 overnight on this same campaign and this same
`sim.json`, and had **already enumerated the quant ladder and recorded the vision
modality** in `CLOSING-ANSWER.md`.

**Cause: I did not re-read `git log` before taking the round.** The standing rule for this
repository is one session per campaign, check the log before each round. I checked it at the
start of the session and then took four rounds without checking again, across a date change,
while another session committed 33 rounds.

## What this round still establishes, since it was run

Both findings were reached **independently**, from the repository's file listing rather than
from the other session's source, and they agree:

- the ladder bottoms out at **UD-IQ1_S, 171,728,749,504 B = 171.73 GB**, 1.49x over the
  115.4 GB working set, with all nine rungs over;
- the listing cross-checks against disk exactly (190,584,243,104 B for UD-IQ2_XXS);
- **Inkling-2-Small is a vision-language model** (`image-text-to-text`, three `mmproj`
  projectors) while the fixed 20-task capability set is text-only;
- and, newly derived here, **a smaller quant does not rescue a streaming engine either**:
  UD-IQ1_S gives a 0.209 tok/s ceiling and UD-IQ1_M 0.185, still 31x and 35x short.

An independent agreement is worth something. It is worth much less than the round cost.
