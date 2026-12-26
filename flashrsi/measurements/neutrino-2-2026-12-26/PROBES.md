# Neutrino-2 — catalogue probes and the 131K window, m1u, 2026-12-26

Taken at the operator's instruction, after the capability run, to settle whether
Neutrino-2 can take the catalogue's **t128k** pick. A second isolated venv was
built for this (fermion-research 0.3.37, Python 3.12), the 4.84 GB weights and
the 131 MB draft head were downloaded again, and everything was deleted after.
Host load 3.57 at the probes.

## The catalogue's own two probes — both PASS

Run with the catalogue's unmodified harness,
`flashrsi/local-mind-catalog/toolprobe.py`, the same instrument that verified
the 23 existing picks, against `fermion serve neutrino-2` on port 8137 at its
**default settings** (tool-profile `graded`, ctx 32768, Fermion-KV Balanced).

| probe | verdict | evidence |
|---|---|---|
| `check_17x23` | **pass** | content `391`, `finish_reason` stop, 2 completion tokens, `reasoning_present` false |
| `tool_call` (streaming) | **pass** | one reconstructed call, name `get_weather`, arguments `{"city": "Paris"}` parse as JSON, `finish_reason` `tool_calls` |

Three runs, all passing: `tool_choice` **auto** twice and **required** once
(`probes/toolprobe-auto.json`, `-auto-r2`, `-required-r2`). The tool call arrives
as real streaming `delta.tool_calls` deltas with an id, not as text the probe had
to salvage.

## The 131,072 window — exercised, 5/5

The card's 131,072 is real on this host, but **not at the default**:
`fermion serve` opens **32,768** unless `--ctx 131072` is passed, and at 131072
the runtime switches the KV from **Balanced (303.3 MB)** to **Compact
(813.7 MB)** by itself (`probes/serve-config.txt`).

Needle-in-a-haystack through the OpenAI endpoint, temperature 0, seed 1: an
operations log of numbered filler lines with one line carrying a code, then
"reply with only the code" (`probes/longctx.py`).

| prompt tokens | needle depth | found | wall |
|---|---|---|---|
| 60,770 | 50% | **yes** | 186.6 s |
| 63,301 | 50% | **yes** | 197.8 s |
| 96,131 | 50% | **yes** | 355.6 s |
| **123,877** | 50% | **yes** | 519.2 s |
| **123,781** | **90%** | **yes** | 520.8 s |

Five for five, including 94% of the window and a needle at 90% depth. Prefill at
123,877 tokens is about **239 tok/s**, against **442 tok/s** at the bench's
2,287 tokens: the rate falls ~46% across the window, which is the number a reader
sizing a 100k-token agent turn needs — a full-window prefill is **8.7 minutes**.

## What the 131K config costs in decode

Measured in the 131072/Compact config by the slope method (same prompt at 64 and
512 output tokens, so prefill cancels): **31.02 tok/s**, naive 31.43
(`probes/decode131.json`).

Against **32.4 tok/s** in the default 32768/Balanced config, choosing the full
window costs about **4% of decode**. The earlier headline figure was taken in
the 32K config and this one is not, so the two are stated separately rather than
averaged.

## Caveats

1. Needle retrieval is **not** long-context reasoning. It shows the window is
   addressable and the attention reaches the token; it does not show the model
   can use 124k tokens of context to do work.
2. One run per cell. The pass/fail is unambiguous, the wall times are single
   readings.
3. The filler is random words from a small vocabulary, which tokenises at about
   50 tokens a line and is not natural text.
4. Still **no published coding-agent benchmark** for this model: no SWE-bench
   Verified, SWE-bench Pro, Terminal-Bench, Aider polyglot or LiveCodeBench
   score exists to put in the catalogue's coding column. The probes remove the
   "unproven tool calling" objection; they do not supply that score.
