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
- Like-for-like status: **all 40 layers on GPU** and the **top-k merge** is
  live. One warm-up discarded, three measured 128-token generations at a
  1019-token prompt: median **183.93 ms/step = 5.437 tok/s**, outputs
  identical. The llama.cpp target is 24.8, so the gap is **4.56x**; prefill is
  still ~190 s against the reference's 207 t/s, and the server is single-slot
  rather than four. The per-step census now shows attn_out ~70 ms, routed_moe
  ~63 ms, moe_slab ~46 ms and attn_project ~34 ms; those are the next targets.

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

Coder like-for-like round (1019-token prompt, 128 generated, x3, warm slab):

```sh
python3 bench/v41_coder_round.py --dry-run   # measure, do not write the ledger
python3 bench/v41_coder_round.py             # write coder_kpi
```

The model path can be overridden with `DS4_V41_MODEL`; the benchmark starts and
stops its own server.
