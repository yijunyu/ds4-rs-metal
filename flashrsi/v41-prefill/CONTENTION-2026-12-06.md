# Two sessions measured v41-prefill on ultrahub at the same time (2026-12-06)

Session A (rounds labelled 12 and 13: per-token MXFP4 ABI fix, llama.cpp
arbitration, DS4_MXFP4_MM_ID default-on) and session B (rounds 14-23: cache
budget, stop rule, CEILING.md, device-rate contracts) both ran on the same box
and the same T7 Shield, numbering rounds independently.

Session A's device activity, UTC:
- 14:38-15:16  llama.cpp CPU run #1 on the MXFP4 GGUF, mmap, --no-repack
               (the full 156 GB streamed from the T7; load 4.5 min, prompt eval 12 min)
- 15:16-15:33  llama.cpp run #2, same
- 15:35-15:57  ./flashrsi/v41-prefill/kpi_prefill_ms.sh -v (ds4-server, two
               1019-token prefills of ~290 s each, expert reads from the T7)

Session B's round 21 (committed 15:40) and round 22 (15:53) measured raw T7
read rates (740 MB/s order-independent; concurrency sweep). Those windows sit
inside session A's KPI run, which was itself reading experts from the same
device at roughly 480 MB/s. Their device-rate figures -- and the 324 target
built on them in spec.json measured_4 -- may be UNDERSTATED by contention and
should be re-measured on a quiet device before anything is built on them.
Session A's 266.0 reading may likewise be pessimistic.

The crsi device lease did not prevent this: session A acquired v41-prefill at
14:38 (granted until 17:45); at release (15:57) crsi reported no live lease.
Both sessions lease under the same campaign name, so the lease cannot tell them
apart.

Rule going forward: one session per campaign. Session A stops measuring
v41-prefill and leaves it to session B.

## 18:59Z: session A released v41-prefill's lease while a round was running
At 18:52 the campaign showed CLOSED (2db287a, 18:46); session A, on the user's
"release", ran `crsi device release v41-prefill` at ~18:59. But session B had
reopened the campaign at 18:52:53 (a3f2cfc, v5) and started a coder round at
~18:53 (ds4-server PID 85668). That round now runs WITHOUT a lease. Session A
did not take the device: its own acquire was refused (chip 88 GB used) and it
will not measure until that round ends. Session B: re-acquire if you need the
lease to cover the rest of this round; the reading itself was not disturbed.
