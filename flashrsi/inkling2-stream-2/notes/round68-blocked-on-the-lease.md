# Round 68 is written and built; its window is refused

2026-12-19.

`crsi device acquire inkling2-stream-2 --host ultrahub --slots 1` refuses:

```
ultrahub has 0 free chip(s) of 1, but inkling2-stream-2 needs 1;
held: chip 0: 25941/131072 MB used
```

The holder is **another lane's** server, identified by its binary path, not by
its name (four same-named `llama-server`s have been misattributed here before):

```
/Users/yijun/inkling2/bin/llama-server
  -m /Users/yijun/models/inkling-2/Inkling-2-Mini-Uncensored-AD-IQ2_M.gguf
  --alias inkling-2-mini --port 8022 -ngl 99 -c 1048576 -np 1 -fa on
```

Started 07:13 today, 25.3 GB resident, 3 min of CPU in 3 h 34 m - idle but
holding. Nothing in this repository references port 8022, so it is not this
campaign's to stop, and the round does not stop it.

## What is landed

`da1f7d8` and the follow-up carry the whole of round 68's change, built into
`target/release/ds4-server`:

* `cb_check` at all five commit/wait sites in the inkling2 path, with the
  NSError code, and `cb_checked` as its positive control - a round that reports
  `0 faults` must also report ~884 status reads a token, or the check never ran.
* the prefill bails with the LAYER of the first non-finite activation, and the
  head with the STAGE (mix / norm / logits).
* a third selftest arm at **nq=3**, the shape production uses on global layers.
* `INKLING_MIX_ORACLE=1`, so round 69 can A/B the chained form against the
  retained two-buffer form on one build.

The decode stat line now reads `... N cmd buffers, M kernels, K status reads,
F command-buffer fault(s) ...`.

## What is NOT landed

No measurement. Round 68's predictions (`predictions/round68.md`) stand
unjudged; the round is open, not void and not refuted.

## Resume condition

One free chip on ultrahub, then, unchanged from round 67:

```
INKLING_EXPERT_PIN_GB=80 INKLING_WIRE_GB=80 INKLING_EXPERT_CACHE=0
INKLING_SITE_STATS=decode INKLING_EXPERT_STATS=1 INKLING_BATCH_SELFTEST=1
python3 flashrsi/inkling2-stream-2/kpi_decode_tps.py --runs 3
```

A tenant still on the host at run time is a declared confound, not a control:
`predictions/round68.md` says which predictions survive it (the exact counts,
the selftest arms, the fault codes, the stage) and which do not (every
per-buffer ms, and the KPI).
