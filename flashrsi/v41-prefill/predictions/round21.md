# v41-prefill round 21 -- prediction (written before measuring, 2026-12-06 ~14:5xZ)

First round under the new contract (target 355). It tests the contract's OWN
load-bearing assumption before any engine code is written against it.

## What the new target rests on

Target 355 = 207 s = 148.8 GB of expert weights at 75% of the measured 958 MB/s
sequential rate. It assumes that reading the expert set IN FILE ORDER is
materially faster than reading it in router-bias order on this device. The
evidence so far is suggestive but not paired: 958 MB/s came from 16 MB
sequential `dd` in the uncached tail, 638 MB/s from 24 random 13.4 MB reads. Two
different block sizes, two different regions, one arm per pattern.

Exact geometry now read from the GGUF tensor table rather than inferred:

    blk.N.ffn_gate_exps.weight  [4096, 2048, 256]  1 154 979 840 B
    blk.N.ffn_up_exps.weight    [4096, 2048, 256]  1 154 979 840 B
    blk.N.ffn_down_exps.weight  [2048, 4096, 256]  1 149 763 584 B
    per layer 3 459 723 264 B; x 43 = 148.77 GB = 95.4% of the 156.0 GB file
    per expert 13.52 MB (4.512 + 4.512 + 4.491)

This revises the 147.1 GB in CEILING.md up by 1.2%, so the exact target is 353,
not 355. Not re-cutting the contract over 0.6%; recorded here instead.

## Design

A paired, counterbalanced, equal-volume test. Both arms read THE SAME BYTES --
every one of 256 x 3 expert slices from three whole expert tensors of one layer,
3.46 GB -- and differ only in the ORDER.

- arm SEQ:  the 768 slices in file order.
- arm SCAT: the same 768 slices, shuffled (what bias-ranked slot filling does).
- order SEQ, SCAT, SEQ, so SCAT is bracketed in time and a monotone drift cannot
  produce the result.
- `F_NOCACHE` on the descriptor, and a layer whose tensors live PAST 138 GB,
  because rounds 18 and 20 left the first ~136 GB of the file in page cache,
  where `dd` reports 3.7-9.0 GB/s and measures nothing but RAM.

## Prediction

- magnitude **+1.50** -- the SEQ/SCAT throughput ratio.
- SEQ near 958 MB/s, SCAT near 638 MB/s, each within 15%.
- the SEQ-to-SCAT gap exceeds the SEQ1-to-SEQ2 gap. That is the claim with
  teeth; without it the ordering effect is not separated from drift.
- falsifiers, in order of what each would mean:
  - the ratio is under 1.15. The device does NOT reward sequentiality at a
    13.5 MB block -- the slices are already large enough to saturate it -- so the
    sequential-scan lever is DEAD, and with it the only mechanism behind target
    355. The contract would have to come back to about 255, i.e. to where
    round 18 already measured, which would mean this campaign is finished and
    its residue is entirely storage.
  - SCAT measures at or above 900 MB/s. Then the 638 MB/s input was contended or
    mismeasured and the whole floor arithmetic in CEILING.md needs redoing
    before any target stands.
  - EITHER arm exceeds 1500 MB/s: it is reading RAM, not the T7. The arm is
    VOID for caching, not evidence about ordering. Re-run further into the tail.
  - |SEQ1 - SEQ2| exceeds |SEQ_mean - SCAT|: drift swamps the lever, record
    inconclusive.
- the campaign KPI is NOT read this round. Per the lesson taken from `crsi meta`
  after rounds 16, 17 and 19, that is recorded as a non-numeric delta on the KPI
  and the round is judged on its claims, not on a "0" that no instrument tested.
