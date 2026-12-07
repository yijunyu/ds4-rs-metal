# Round 1: the KPI is measurable and it measures the read SIZE, not the model

Measured 2026-12-07 while the configured run was in flight, under a granted lease.

## What was measured

| quantity | value | how |
|---|---|---|
| model's volume | `/Volumes/Data` = `/dev/disk8s1`, **Protocol: USB** | `diskutil info` |
| its throughput under the run | **~40 MB/s**, 31 KB per transfer, ~1290 IOPS | `iostat` x3 samples |
| llama-bench CPU | **1.7%** (45.85 s CPU over 45:29 wall) | `ps -o time,etime` |
| llama-bench resident | **0.0 GB** after 45 min | `ps -o rss` |
| active bytes per token | **3.15 GB** = 48 layers x 8 experts x 8.2 MB | GGUF header |

The 3.15 GB is self-consistent with the file: 384 experts x 48 layers x 8.2 MB is 151 GB,
and the model is 190.6 GB, so the experts account for the bulk of it.

## The mechanism, not just the slowness

llama.cpp mmaps the weights, so a weight access is a **page fault, serviced in ~16 KB
units**; `iostat` shows 31 KB per transfer. Over USB that is random small I/O, and it
delivers **40 MB/s**.

The retired ds4_metal engine read the same class of weights over the same kind of bus in
**4 MiB explicit regions** (33,024 of them per pass) and the retired campaign measured
**500-600 MB/s** device delivery doing it.

**Same bus, same weights, ~15x the effective bandwidth, and the only difference is the
size of a read.** That is the finding. It is a property of the access pattern, not of
Inkling-2-Small.

## What that does to the round as registered

The configured measurement is `-n 128 -r 3`, i.e. 384 tokens. At 3.15 GB per token and
40 MB/s that is **about 10 hours** -- it cannot finish inside the lease, and the number it
would eventually print would be a USB random-read rate wearing a tok/s label.

The run was NOT killed: Metal work may be in flight and killing it wedges the GPU until a
reboot. It is left to finish or to be reaped at the lease boundary.

## What this says about the host, measured not assumed

There is **no non-USB location on m1u that can hold this model**: the internal volume has
73 GiB free of 926 GiB, and both external volumes are USB. So on this host the model must
stream over USB, and the only lever on that is the read size -- which belongs to the
engine, not the model.

This sharpens the capacity wall the spec declared. The spec said 190.6 GB exceeds 128 GB of
RAM so the model cannot be resident. The measured form is stronger: **it cannot be resident
AND it cannot be on fast storage**, so every decode token pays USB latency, and how much it
pays is set by how large a read the engine issues.

## Correction to this campaign's own prediction

round1.md predicted 5.5 tok/s by scaling DeepSeek-V4.1-Flash's 6.492 by the ratio of active
bytes. The same file declared that DS4 reached 6.492 with an explicit 39.7 GB expert cache
while llama.cpp has only the page cache. **Naming a confound and then predicting as though
it were absent is not a caveat, it is an error**: the declared asymmetry should have changed
the number, and the measured mechanism is that very asymmetry, with a ~15x factor attached.

The registered falsifier "median below 3.5 means something beyond streaming bandwidth
dominates, most likely cold page-cache re-reads" is about to fire, and its stated diagnosis
is only half right: the page cache is thrashing, but the reason the thrashing costs so much
is the 16 KB fault granularity over USB.

## Not claimed

- Any tok/s figure for Inkling-2-Small. None has been measured; the engine has not printed
  one, and nothing here should be quoted as the KPI.
- That `--no-mmap` fixes it. It would issue large reads, but it also wants the weights in
  RAM, and 190.6 GB does not fit in 128 GB. Whether llama.cpp has a middle path is the next
  question, not a result.
- That Inkling-2-Small is slow. What is measured is that **this engine** on **this host**
  cannot read its weights fast enough to decode it at a usable rate.
