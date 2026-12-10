# Round 1 — baseline: what the streaming engine does with an `inkling2` GGUF today

Written 2026-12-10, before the reader's first run. **No code has been changed.**

## Disclosure first

The engine was invoked by hand twice while this contract was being opened, so the refusal below is
already known. What round 1 tests is therefore not "does it load" — it is **whether the KPI reader
classifies that refusal as the number 0 rather than as MISSING or FAIL**, which is the property the
whole campaign's baseline rests on. The prediction is written with that disclosure, not as if the
refusal were unknown.

## What was read from source before predicting

- `crates/ds4_server/src/backend.rs:104` dispatches by GGUF architecture: `laguna`, `glm*`,
  `qwen2`/`qwen3`, `deepseek41`. There is **no `inkling2` arm**.
- The unmatched arm falls through to `AnyRunner::Ds(decode_runner::DecodeRunner::open(path))`, whose
  first act is `validate_ds4_layout(path)`. That validator reads `deepseek41.*` metadata.
- The shard header itself is well-formed GGUF v3: `general.architecture = inkling2`,
  `inkling2.block_count = 48`, 73 KV pairs. So the failure is not a parse failure.
- The model is presented as a **directory** of five shards, which is the form the frozen benchmark
  uses (and the form `/Volumes/Data/coder/IQ2_XXS` uses for the target's own measurement).

## The prediction

| field | value |
|---|---|
| metric | single-stream served decode tok/s, Inkling-2-Small on the ds4 engine |
| direction | flat |
| value | **0.000**, unchanged from the campaign's starting point |
| basis | the arch has no runner, and the fallthrough validator expects DeepSeek metadata |

**Falsifiers, written before the run:**

- **F1** the reader reports a rate above 0 — then the engine runs this model and the whole premise
  of the port is wrong;
- **F2** the reader reports MISSING — then the shard-byte guard or the path is wrong, and the round
  measured the instrument rather than the engine;
- **F3** the reader exits 3 (FAIL) — then the refusal is not "model load failed", and the reader's
  classification is wrong even though the KPI is still 0;
- **F4** the server binds — then the model was opened and something other than the load is at issue.

## What round 1 is not

It is **not** a port and it records no engine change. It fixes the baseline the campaign is measured
against, and it proves the reader can tell "the engine refused the model" apart from "the model is
not there" — which is the distinction the contract's KPI text promises.

## The first milestone after it

The loader must open the five-shard set and build the vocabulary before any graph work is
meaningful. That is the next round's edit, not this one's.
