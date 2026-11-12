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
- Reference semantics resolved (2026-11-11): an already-running `b1-7071ba3`
  server on `:8017` re-measured at **23.93 / 23.33 / 23.75 tok/s** on three
  warmed single 128-token generations (1015-token prompt), so 24.8 is a
  **per-request** rate, not a four-slot aggregate. Four concurrent generations
  on the same server gave **17.5 tok/s end-to-end** (512 tokens / 29.25 s,
  per-slot decode 9.27 tok/s): batching four rows costs ~2.6x a single step and
  buys 1.56x aggregate. `bench/v41_slots.py` measures our side of that; see
  `flashrsi/campaign.json`.
- Current: **6.246 tok/s at 160.11 ms/step** -- two independent pinned rounds
  (159.98 and 160.11 ms), byte-identical text, after llama.cpp's q5_K algebra
  replaced the naive one in every Q5_K matvec. Measured while the resident
  reference server held 78 GiB (F5), so it is a lower bound. Previous best:
  6.031 at 165.81 ms.
- Earlier like-for-like status (before the Q5_K algebra work): **all 40 layers
  on GPU** and the **top-k merge** is live. One warm-up discarded, three measured 128-token generations at a
  1019-token prompt: median **183.93 ms/step = 5.437 tok/s**, outputs
  identical. The llama.cpp target is 24.8, so the gap is **4.56x**; prefill is
  still ~190 s against the reference's 207 t/s, and the server is single-slot
  rather than four. The per-step census now shows attn_out ~70 ms, routed_moe
  ~63 ms, moe_slab ~46 ms and attn_project ~34 ms; those are the next targets.

The V4.1 expert cache is pinned at **96 slots/layer** since 2026-11-12
(owner-approved amendment; two same-session A/B pairs favoured it by 7.4%
and 7.0%). `DS4_V41_EXPERT_CACHE=0`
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

Served-path census (one line per token from the process that actually serves):

```sh
DS4_V41_CB_CENSUS=1 DS4_V41_MODEL=/Volumes/Data/coder/IQ2_XXS \
  DS4_V41_MAX_TOKENS=16 DS4_V41_CTX=262144 python3 bench/v41_served_bench.py
```

Four-slot serving rate (four concurrent 1019-token requests, 128 generated,
ctx 262144; the objective's concurrency protocol):

```sh
python3 bench/v41_slots.py --dry-run --json   # measure, do not write cluster_kpi
python3 bench/v41_slots.py                    # write cluster_kpi
```
