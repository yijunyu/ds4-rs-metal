# Round 7 — the expert cache

Written 2026-12-10, before the cache is built.
The round keeps a per-layer LRU of dequantised experts in the session: 8 slots per layer, 48
layers, the 8-of-384 router selecting into it. It is the mode M3's plan names, measured on the
reference rather than the served path.

## What was read before predicting

- Round 5's trace, replayed at 8 slots: aggregate **38.4%** (per-layer min 11.2%, median 38.2%,
  max 62.9%), leaving **2.37 GB/token** of expert reads from 3.85 GB at zero hits. The 16-slot
  point is 50.7% but 97.8 GB of f32; 8 slots is 49 GB.
- One expert in f32 is 127.4 MB (`ffn_gate_up_exps` 84.9 MB + `ffn_down_exps` 42.5 MB); 8 slots
  x 48 layers is **48.9 GB**. The dense cache from round 6 is ~10-15 GB of f32; the host has
  ~95 GB free (5807690 free 16 KB pages) right now.
- The round-6 steady step is **3,848,604,192 B** and 3.87-3.91 s warm. The 3,848,601,600 B of
  experts are dequantised to ~49 GB of f32 every step; that dequant is the step's dominant cost.
- The trace's first positions are cold: position 0 has no hits, so the early steps cannot show the
  38.4% steady rate. The witness is therefore read on the last eight of sixteen decodes.

## The prediction

| field | value |
|---|---|
| metric | single-stream served decode tok/s, Inkling-2-Small on the ds4 engine |
| direction | flat |
| value | **0.000**, unchanged |
| basis | the cache is a CPU reference change; no served path is added, so the reader still reads the load refusal |

The round's **witnesses**, stated as predictions too:

- **W1** the 8-slot session's five-token prefill and sixth-token decode are **bit-identical**
  (`cmp`) to the full-pass oracle; the cache stores the same f32 the per-call dequant produces;
- **W2** over the last eight of sixteen decodes the step reads **<= 2.8 GB** (predicted 2.4-2.6 GB),
  down from 3.85 GB, i.e. the cache is hitting at least ~27%;
- **W3** those same steps average **<= 3.5 s** (predicted 2.8-3.3 s), down from 3.87-3.91 s;
- **W4** the frozen KPI reader still returns `0.000` with exit 0.

The first step is the preload (dense weights + the first 8 experts per layer) and is reported
separately. The time is phase-sensitive; the byte count is the primary witness.

## Falsifiers

- **F1** the logits differ from the full-pass oracle → the cached f32 or the LRU order is wrong;
- **F2** the steady step reads more than 3.0 GB → the cache is not hitting (a key, capacity, or
  eviction error);
- **F3** the steady step averages more than 3.7 s → the cache saves bytes but not dequant work;
- **F4** the process cannot hold 49 GB (allocation failure or swap) → the lever is not affordable
  on this host;
- **F5** the reader exits 3, or reports a rate above 0.

## What this round is not

It is not the served path, not the KPI and not the Metal port. It removes the expert dequant and
re-read from the reference step; the remaining per-token cost is the expert misses (0.93 GB at 96
slots in the trace's steady state) plus the dense weights, which round 5 and round 6 already priced.
