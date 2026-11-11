# V4.1 served-decode campaign

Pinned KPI: **warm served decode tokens/s** for DeepSeek-V4.1-Flash on
`UD-IQ1_S` (M1 Ultra 128 GiB).

Protocol: 5-token prompt (`"The"`), greedy, 16 generated tokens, three 16-token
warm-up passes, then four measured runs. The rate is `1000 / median(step_ms)`
from the engine's own `ds4-profile: ... step(engine)=Nms` line.

- Harness: `bench/v41_served_bench.py`
- Round reader: `bench/v41_round.py`
- Ledger: `benchmarks/v41/state.json`
- Baseline: **5.146 tok/s**
- Target: **6.5 tok/s**
- Latest: **5.683 tok/s** (default 64-slot expert cache, ~20 GiB)
- Cache knee: 96 slots is **24.72 GiB** and thrashes the model page cache
  (6.0–9.35 s/token in the round that tried it), so the search moved off
  cache size.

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
