# Round 59 prediction — written BEFORE measuring, with ~7.9 h of transfer left

## Why this round exists now and not after the weights land

The transfer completes into a host nobody has checked for a **loader**. The KPI is
`single-stream decode tok/s, Inkling-2-Small` and every rate this campaign measured was
taken on a machine too small to hold the model. 910c can hold it. But holding it is not
running it, and the prerequisite has never been verified: **is there a program on 910c
that can open a five-shard split GGUF at all?**

Checking after 190.6 GB arrives wastes the whole transfer window. Checking now leaves
7.9 hours to fix a gap. **So this round is the prerequisite audit, and it is written
before the measurement because a prerequisite confirmed after the fact is a prerequisite
fitted to what was found.**

A memory entry makes this a real risk rather than a formality:
`ds4-decode-runner-cannot-open-a-split-gguf` — the ds4 runner on this host **cannot open a
split GGUF**, and Inkling-2-Small-UD-IQ2_XXS is exactly that: five shards.

## P1 — a loader that can open a split GGUF exists on 910c

**Prediction: PRESENT, with ~0.55 confidence.** aarch64 llama.cpp builds have been used on
this host for DS4 work, so a `llama-cli` / `llama-bench` / `llama-server` is more likely
present than not. But the one runner I have a durable record of **refuses split GGUFs**,
so "a binary exists" and "a binary can open this file" are different claims and only the
second one matters.

- **F1a** a llama.cpp-family binary exists AND its version postdates split-GGUF support →
  prerequisite clear, measurement is schedulable.
- **F1b** a binary exists but is the ds4 runner only, or predates split support → **the
  transfer lands into a host that cannot read it**, and the fix (build, or merge the shards
  with `gguf-split --merge`) must start inside the 7.9 h.
- **F1c** nothing of the family exists → the gap is a build on aarch64, which is hours, and
  must start now.

## P2 — memory bandwidth, the quantity that sets the resident ceiling

Resident, the rate stops being a page-cache question and becomes a **bandwidth** question.
The geometry is already measured: **3.8486 GB of expert bytes per token.**

**Prediction: aggregate STREAM-like copy bandwidth ≥ 50 GB/s**, on the reasoning that a
2010 GB host is multi-socket with many DDR channels. Band **[20, 400] GB/s** — deliberately
wide, because I have measured nothing here and a guess dressed as a range is still a guess.

Implied rate, bandwidth-bound and nothing else: `tok/s = BW / 3.8486 GB`.

| measured BW | implied tok/s | against target 6.49 |
|---|---|---|
| 20 GB/s | 5.2 | **short** |
| 25 GB/s | 6.5 | **exactly at target** |
| 50 GB/s | 13.0 | 2.0x over |
| 150 GB/s | 39.0 | 6.0x over |
| 400 GB/s | 104 | 16x over |

- **F2a** BW ≥ 25 GB/s → **6.49 is bandwidth-reachable**, and the target stops being
  absurd for the first time in this campaign. This is the single most informative outcome.
- **F2b** BW < 25 GB/s → **the target is unreachable on this host too**, for a different
  reason than on the Studio: not capacity, bandwidth. That would be a genuine finding and
  it would close the campaign with a measured ceiling rather than a decision.

## P3 — what will actually be measured is BELOW the bandwidth bound

**Prediction: the observed rate will be 0.2x–0.6x of P2's implied figure.** A CPU decode of
an IQ2_XXS MoE pays dequantisation on 3.85 GB/token, and the campaign's own history is that
the bound I name first is not the bound that binds.

- **F3** observed within 0.2x–0.6x of the bandwidth bound → the model is bandwidth-shaped
  with a constant dequant tax.
- **F3-alt** observed below 0.1x → **compute-bound, not bandwidth-bound**, and the resident
  placement did not buy what the whole transfer was for. This is the outcome that would make
  the 10.5 h a price paid for a negative result — which is still a result, and is the reason
  to name it in advance.

## What this round cannot settle

Whether 910c's NPU can be used for the decode at all. That is a separate axis; this round
measures the host as a CPU-plus-RAM machine, which is the placement the transfer actually
creates. Nothing here is an argument that the NPU path is absent — only that it is not
what is being measured.

## Instrument discipline, given the day's record

Seven instruments of mine returned a value while pointing somewhere else today. So:
- read a binary's **real path and `--version`**, never a name on PATH
  (`tile-on-path-is-an-artifact-not-the-tree`);
- any bandwidth number comes with the **thread count** it was taken at, because one
  process is not a rate (`one-process-is-not-a-rate`);
- the bandwidth probe must not be run against the transfer's own I/O, and its effect on the
  transfer rate is re-measured after, so the probe does not pay for itself in lost download;
- print **whole lines**, not fields — that is what caught the swap misread one round ago.
