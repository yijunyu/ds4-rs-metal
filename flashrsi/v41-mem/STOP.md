# v41-mem: the target is below the storage floor, and the stop rule has fired

Written 2026-12-06 without a device window (ultrahub leased to v41-prefill).

## The KPI asks for the same gate v41-prefill retired

kpi_v41_fast_probes.sh counts a probe as fast when its PREFILL is under 150 s,
on the same model (DeepSeek-V4-Flash-MXFP4.gguf on the T7 Shield, DS4_SSD_STREAM=1)
and the same 1019-token prompt. That is exactly v41-prefill's old target 409
(556 - 150000/1019), which v41-prefill/CEILING.md and spec.json measured_3/4 showed
to be below the storage floor:

- a 1019-token prefill touches essentially all 256 experts of all 43 layers
  ((250/256)^1019 = e^-24), i.e. 147-149 GB of expert weights;
- the T7 delivers 740 MB/s for the expert access pattern (order-independent,
  round 21) and 958 MB/s at best sequentially;
- 148.77 GB / 740 MB/s = 201 s; even at 958 MB/s = 154 s. Both exceed 150 s.

(Caveat: rounds 21-22's device rates may be understated by contention with a
concurrent KPI run -- see ../v41-prefill/CONTENTION-2026-12-06.md. The 958 MB/s
sequential dd figure predates that window and alone already gives 154 s > 150 s.)

So "two consecutive probes under 150 s" cannot be reached by any engine change
on this machine and drive; only more RAM (whole expert set resident) or faster
storage moves it.

## The declared stop rule has also fired

spec.json: stop after two consecutive rounds with no realised prediction.
Recorded verdicts in order: no-effect, no-effect, no-effect, no-effect, no-effect, partial, no-effect, no-effect, no-effect. The trailing rounds are no-effect
(crsi go: 2 realised, 7 unrealised of 9). The installed crsi binary does not read
stop_consecutive_unrealised (see v41-prefill/STOP.md), so it still reports READY.

## Recommendation
Do not spend device time on v41-mem as specified. Either close it, or re-contract
it with a bar grounded in the measured floor (as v41-prefill did: 85% of device
rate -> ~236 s), which would make it a duplicate of v41-prefill's KPI -- so
closing is the simpler choice. Decision left to the user.
