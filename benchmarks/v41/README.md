# V4.1 served-decode campaign

Pinned KPI: **warm served decode tokens/s** for DeepSeek-V4.1-Flash on
`UD-IQ1_S` (M1 Ultra 128 GiB).

Protocol: 5-token prompt (`"The"`), greedy, 16 generated tokens, three 16-token
warm-up passes, then eight measured runs. The rate is `1000 / median(step_ms)`
from the engine's own `ds4-profile: ... step(engine)=Nms` line. Eight runs are
the pinned count because four runs let one 185–190 ms outlier decide a 4.5 %
median swing.

- Harness: `bench/v41_served_bench.py`
- Round reader: `bench/v41_round.py`
- Ledger: `benchmarks/v41/state.json`
- Baseline: **5.146 tok/s**
- Target: **24.8 tok/s** — stock llama.cpp `7071ba3`, Metal, on the six-shard
  GSQ-RCO Coder IQ2_XXS export (182.7 GB), `-ngl 99 --lazy-mode on -ub 512
  -np 4 -kvu -c 262144`, `cache_prompt` off, one warm-up discarded, median of
  three warmed 128-token generations.
- Like-for-like status: the Coder export now **runs end-to-end** through a CPU
  fallback for its IQ1_M/IQ2_XS experts. That is a correctness bridge, not a
  serving path: one 5-token prompt to one token took **65.9 s** (~0.015 tok/s,
  output `"I"`), roughly 1600x below the 24.8 target. The next gate is fused
  GPU IQ1_M/IQ2_XS gate-up and sum6 kernels, then the 128-token x3 harness.
  The export is mixed per layer: 14 layers are IQ1_M/IQ1_M/IQ1_M, 5 are
  IQ2_XS/IQ2_XS/IQ1_M, 5 are IQ2_XXS/IQ2_XXS/IQ2_XXS, and the rest mix the
  three types. Four fused kernels are missing: IQ1_M pair, IQ1_M sum6,
  IQ2_XS pair, IQ2_XS sum6.
- Latest: **6.754 tok/s** (default 72-slot expert cache, ~18.5 GiB, 8-run median)
- Gap: 6.754 / 24.8 = **0.272** of the llama.cpp reference
- Cache knee: 96 slots is **24.72 GiB** and thrashes the model page cache
  (6.0–9.35 s/token), and 80/76 slots measured below 72, so 72 is the measured
  knee. The output pool is pinned at idle 128 / cap 1.5 GiB.

The V4.1 expert cache is on by default at 64 slots/layer; `DS4_V41_EXPERT_CACHE=0`
disables it and `48` is the cheaper ~15 GiB setting. A round that is slower than the best stored measurement is rejected and does
not overwrite the ledger; the baseline is the campaign start, the current is the
best configuration measured so far.

Run one round:

```sh
cargo build --release -p ds4_server --features metal
python3 bench/v41_round.py
V41_NEXT="next lever" python3 bench/v41_round.py
```

The model path can be overridden with `DS4_V41_MODEL`; the benchmark starts and
stops its own server.
