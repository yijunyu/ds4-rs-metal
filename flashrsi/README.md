# flashrsi: V4.1-Flash decode campaign

The campaign contract. `benchmarks/v41/state.json` holds the numbers; this
directory holds the goal, the KPI readers, and the round history the agents
pane reads.

- **Goal** — raise served warm decode on the six-shard GSQ-RCO Coder IQ2_XXS
  export from the measured 6.031 tok/s toward the recorded llama.cpp 24.8 tok/s,
  byte-identical, 256K, and measure the four-slot concurrency the objective
  requires.
- **Primary KPI C** — single-slot warm decode, pinned 1019-token prompt, 128
  generated, ctx 262144, 3 runs, median `step(engine)`.
  Reader: `python3 bench/v41_coder_round.py --dry-run`.
- **Secondary KPI C4** — four-slot aggregate decode, first measurement.
  Reader: `python3 bench/v41_slots.py --json`. Target unresolved: `-np 4` is a
  four-slot configuration but "median of three 128-token generations" reads as a
  per-request rate (feedback F2). Do not re-base 24.8 on a guess.
- **Gate G** — byte-identical output. A faster candidate with different tokens
  is rejected, not credited.

## One round

Start with the surface check. It reports whether another loop already owns a
file this round would touch, and it is the difference between a PR that merges
and a PR that has to be rebased against a lane that landed first.

```sh
python3 scripts/check_loop_surfaces.py            # exit 0 = clear to start
cargo build --release -p ds4_server --features metal
python3 bench/v41_slots.py --dry-run --json      # C4 (new, ~4 prefills)
python3 bench/v41_coder_round.py --dry-run       # C (3 x 128, 1 warm-up)
tilecov feedback --list                          # open instrument reports
```

Print the block before and after the change, and read every number from the
ledger, never from the previous message. A rejected candidate still prints the
block.

```sh
python3 bench/v41_block.py        # goal / KPI / progress / gate / four-slot / next
```

Negative results go in `benchmarks/v41/state.json` and `docs/DS4_V41_FLASH.md`;
instrument defects go in the feedback queue, never in the KPI.

## Landing a round

A round publishes as a PR. Rebase on `origin/main` first and re-run the KPI
reader on the rebased base: a number measured on a stale base does not publish,
because the base may have moved the ceiling it was measured against. Do not
hand-merge a generated artifact; regenerate it. See
[`docs/FLASHRRSI-LOOP-TANDEM.md`](../docs/FLASHRRSI-LOOP-TANDEM.md) for the
charter, the lease, and the forked-copy rule, and
[`docs/CHANGE-MANAGEMENT.md`](../docs/CHANGE-MANAGEMENT.md) for the repository
rules.

## Frozen

Protocol, model, prompt fixture, runner and 165.81 ms baseline are pinned for
the campaign's lifetime. Changing any of them closes this campaign and opens a
new one; it does not edit the denominator.
