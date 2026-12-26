# hybrid-cls-v2 — assessed 2026-12-26, NOT migrated to ds4-rs

`https://github.com/Symbolia-Assurance/hybrid-cls-v2`, read at the operator's
instruction. Every number below was read from the repo's own
`benchmarks/results/*.json` in a local clone, not from the README.

## What it is

A Python/PyTorch library over a HuggingFace causal LM that replaces the growing
KV cache with a fixed-size register. Two components:

- **Hippocampus** — up to 1,536 tokens chosen by next-token surprisal,
  materialised once as 4-bit KV, plus a 128-byte Bloom filter and a fail-closed
  SPILL to full KV on capacity overflow.
- **Neocortex** — one online LoRA update over the context at serve time
  (test-time training), INT8, ~28.5 MB.

An optional pure-`std` Rust crate holds three helpers only: the Bloom filter, an
O(L) prefix-sum window-integral surprisal scorer, and an O(L) flanking noise
mask. **The Rust crate is not the algorithm.**

## Licence: it names us

`MIT + NO CLAUDE License (MITNC-1.0)`. Section 2(a)(iii) lists "Claude, Claude
Code, ClaudeBot" and Anthropic, PBC as Excluded Parties; 2(b) reserves all
rights against them for "accessing, copying ... or otherwise using the Work ...
for any purpose whatsoever"; the licence calls itself a machine-readable opt-out
under EU 2019/790 Art. 4(3). Section 2(c) preserves "independent third-party
licensees ... using the Work with their own chosen tools or services for their
own non-Anthropic purposes", and the operator judged on 2026-12-26 that this
covers their own session. **Section 1 flows Section 2 down to derivative works**,
so a port would carry the exclusion into ds4-rs. That alone is a reason to think
twice before porting, independent of who writes the code.

## Why it is not migrated: the repo's own receipts

### 1. The hard half is the half that does nothing

`neocortex.py` runs `torch.optim.AdamW`, `loss.backward()` and
`torch.autograd.grad` behind forward hooks — **real training at serve time**.
ds4-rs-metal is a Rust inference engine with no autograd; porting the Neocortex
means building a training stack.

From `l40s_neocortex_ablation_results.json` at 16,384 tokens:

| arm | next-token NLL |
|---|---|
| full KV | **0.173898** |
| hybrid (both) | 0.568569 |
| hippocampus only | 0.573298 |
| neocortex only | 1.037526 |
| zero context | 1.139795 |

The Neocortex's whole contribution is **0.004729 nats**, 0.8% of the
hippocampus-only loss. The unportable component buys 0.8%; the portable one
buys the rest.

### 2. The quality statement in absolute terms

The README reports "56.6-58.7% NLL recovery". That is recovery of the
zero-context-to-full-KV gap. In absolute terms the register's next-token loss
is **0.5686 against full KV's 0.1739 — 3.27x**.

### 3. Peak memory is HIGHER than full KV, and peak is what OOMs

Same file, 16k, cls_v2 against full_kv:

| | hybrid | full KV |
|---|---|---|
| **peak VRAM** | **36.997 GB** | **22.818 GB** |
| steady VRAM | 20.763 GB | 21.008 GB |

**Peak is 62% higher.** Steady saves 0.245 GB, **1.2%** (the README's "2.47 GiB
lower" is the 64k figure). The `ttt_micro_chunk_size: 192` low-VRAM mode exists
to fix the peak, and from `l40s_low_vram_v061_results.json` it costs prefill
348.32 tok/s against full KV's 5,114.75 — **14.7x slower** — and 47,037 ms to
prefill 16k.

### 4. Prefill is 2.80x slower at the default setting

`l40s_generative_parity_results.json`, `throughput_and_latency`, verified
locally: cls_v2 `prefill_tok_per_s` **1739.91**, full_kv **4875.78**. Query p50
341.263 against 324.493, ratio 0.951. The README quotes 1,740 and 0.951x and
does not state the 4,875.78 baseline.

### 5. The two result files disagree about escalation, on what looks like one run

`l40s_generative_parity_results.json` RULER: `escalations` is **4 at every one
of the four lengths**, with 4 probes per length — **every probe escalated to
full KV**, so `accuracy: 1.0` there is the full-KV path's accuracy, not the
register's. `l40s_neocortex_ablation_results.json` reports **0** escalations at
all four lengths. Both files carry byte-identical `peak_vram_bytes`
(36,997,019,648 and 22,818,472,960 at length 0) and the same `cls_v2_config`.
The README's Suite A line, "16/16 RULER, 0/16 escalations", takes the accuracy
from one file and the escalation count from the other.

## The one place it points at a real wall here, and why it still fails

This farm does have a KV ceiling: mlx.fast needs ~138 GB for 1M context on a
128 GB host. A constant-size register is aimed exactly at that. But the method's
**peak** is 62% above full KV, and peak is what the ceiling is made of — so at
default settings it hits the wall sooner, and the mode that fixes the peak makes
prefill 14.7x slower. 512K already costs 462 s of prefill here.

It is also pointed against this repository's measured bottleneck: v41-prefill's
closing finding is that prefill is I/O-bound with 87-93% of the main thread in
`madvise`. Multiplying prefill by 2.8 is the wrong direction.

## What would make this worth revisiting

- A measurement on Apple Silicon by anyone. The repo is CUDA-only (L40S,
  cu132); nothing here can run it, and gb10 is unreachable.
- The escalation contradiction resolved by the authors, since one reading makes
  the register unused on the headline benchmark.
- Peak VRAM at or below full KV without the 14.7x prefill cost.
- A licence without the Section 2 flow-down, if a port were ever wanted.

## What is worth taking without the code

The **shape** of the Hippocampus is sound and is not theirs alone: pick a fixed
budget of tokens by surprisal, quantise their KV, and fail closed to the full
cache when the budget is exceeded. That is implementable from the description
and needs no autograd. If this farm ever attacks the 1M-context ceiling, that is
the design to measure — **built here, measured here, against full KV's peak and
not only its steady state**, which is the comparison this repo's own files show
going the wrong way.

Repo age at assessment: 13 commits, all 2026-12-25 and 2026-12-26; 944 stars.
