# Round 6 — the dense weights, resident

Written 2026-12-10, before the cache is built.
The round keeps the graph's dense weights (q/k/v/rel/gate/output, the input norms, the clips, the
router, the lm head) dequantised in the session's memory, so a decode step stops re-reading them.
The expert stream is untouched; round 5 priced it at 0.93 GB/token for a 96-slot cache.

## What was read before predicting

- The session's steady step read 5,839,342,848 B in rounds 4 and 5. Of that, 3,848,601,600 B is the
  eight experts per layer; the rest is the dense weights, the lm head, the router and the token
  embedding row.
- The embedding row is read once per token, but the byte counter charged the whole
  `token_embd.weight` tensor: `raw()` adds `h.byte_size`, and `row()` called it. That is an
  accounting overcount, not a memory read. It is corrected this round; `row()` now charges the
  row's own bytes. The correction changes no logit.
- The dense + lm head + router are ~1.5-2.0 GB of quantised bytes per step. At f32 they are
  ~10-15 GB of resident memory; the session's KV state for 69 positions is ~27 MB.
- Round 5's trace leaves 0.93 GB/token of expert reads at 96 slots. The dense residency is the
  other half of the byte budget: the ~1.5-2.0 GB that do not change from token to token.

## The prediction

| field | value |
|---|---|
| metric | single-stream served decode tok/s, Inkling-2-Small on the ds4 engine |
| direction | flat |
| value | **0.000**, unchanged |
| basis | the cache is a CPU reference change; no served path is added, so the reader still reads the load refusal |

The round's **witnesses**, stated as predictions too:

- **W1** the cached session's five-token prefill and sixth-token decode are **bit-identical**
  (`cmp`) to the full-pass oracle; the cache changes residency, not arithmetic;
- **W2** the steady-state decode step reads **<= 4.2 GB** (predicted ~3.85 GB, the expert stream
  plus the embedding row), down from the corrected uncached figure; the first step, which loads the
  cache, is reported separately;
- **W3** the frozen KPI reader still returns `0.000` with exit 0.

The step time is **reported as an observation, not a witness**: the host's warm step has ranged
5.24 s to 12.8 s across phases, so a wall-clock band would measure the machine, not the cache.

## Falsifiers

- **F1** the logits differ from the full-pass oracle → a cached value or a load order is wrong;
- **F2** the steady step reads more than 4.5 GB → the cache is not being hit (a name/key mismatch);
- **F3** the reader exits 3, or reports a rate above 0;
- **F4** the process cannot hold the cache (allocation failure or swap) → the lever is not
  affordable on this host.

## What this round is not

It is not the expert cache, not a served path and not the KPI. It removes the dense re-read from
the reference step; the expert miss stream (0.93 GB at 96 slots) is still the served path's cost.
