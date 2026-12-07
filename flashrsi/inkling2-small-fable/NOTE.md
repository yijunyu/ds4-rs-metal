# inkling2-small-fable: transfer note (2026-12-07)

Transferred on the user's confirmation ("confirm the transfer to fable-5.2"):
`crsi transfer inkling2-small --target inkling2-small-fable --target-policy fable-5-2`.

- Source: inkling2-small (policy claude-opus-5), same benchmark, KPI reader and target (6.49 tok/s single-stream decode on m1u).
- Memory carried: 0 attempts, because the source had no sim.json entry yet when the transfer ran (its round 1 was mid-measurement; the first reader run parsed nothing, commit 0017cf7). Re-sync once the source records rounds.
- Re-synced 2026-12-07 13:03Z: source round 1 (inconclusive; 16 KB mmap faults over USB deliver ~40 MB/s, so decode is delivery-bound) copied into sim.json by hand, because `crsi transfer` refuses an existing target id.
- Re-synced 2026-12-07 16:13Z: source rounds 1-2. Source finding f6df14b: llama.cpp 225a534 does not run Inkling-2-Small UD-IQ2_XXS on m1u at all (kIOGPUCommandBufferCallbackErrorOutOfMemory from the first command buffer; recommended working set 115448.73 MB vs 190.6 GB); the 79 MB/s and 93% GPU figures were a retry loop and are withdrawn. The starting held-out for this lane is therefore 'does not run' under the source harness, not a rate.
- Candidate engine for this lane's first round (2026-12-07 16:45Z, from the catalogue): Magnitude 0.3.19 (Apache-2.0, Rust, Metal on Apple silicon) lists Inkling 2 as a supported family and its publisher reports Inkling-2-Small at 18 decode / 129 prefill tok/s on a DGX Spark, a 128 GB machine with a 191 GB file on disk -- so it handles a model larger than memory. Source-reported, not measured here; Magnitude measured SLOWER than llama.cpp on amd395 Vulkan for Inkling-2-Mini (24.4 vs 28.3 tok/s). The source lane's round 4 tries llama.cpp --cpu-moe instead.
- Extra harness, hashed in transfer.json: the retired v41-flash-decode SIM (sim.json, STOP.md, DEVICE-RESIDUAL.md). It is carried as REFERENCE for the streaming-weights regime (expert cache, pread, upload/readback accounting, expert-read bandwidth), not as attempts: it measured a different model and engine, so its entries are not imported into this sim.json.
- The source's own harness (spec.json, kpi_decode_tps.sh, v41-prefill/leased_run.sh) is read in place from flashrsi/inkling2-small/.
- Starting held-out: NOT MEASURED. It must be measured by a fable-5-2 session under a granted ultrahub lease (held by inkling2-small until 2026-12-07T15:50Z), then recorded with `crsi transfer --record inkling2-small-fable --score <x>`. The transfer is not credited until that number exists.
- One session per campaign: the source keeps running in its own session; this lane must not take the lease or edit flashrsi/inkling2-small/.
