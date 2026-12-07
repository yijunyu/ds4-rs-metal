# Round 46 prediction (written 2026-12-07 06:00Z, BEFORE measurement)

Policy: claude-opus-5.5.

## Cause
Round 45: ~1.5 GB/call of upload is widened (BF16 -> F32) router / indexer / compressor
weights copied on every bind, because the widened vector lies outside every registered
mapping and weight_buffer falls back to counted_buffer_with_data.

## Action
DS4_V41_WIDENED_BUF (default on, =0 restores the old path): weight_buffer keeps ONE Metal
buffer per widened vector, keyed on the vector's exact (address, length) while the widened
map holds it; cleared with the widened map at model registration. Same bytes, same kernels.
Binary ds4-server-r46. A = WIDENED_BUF=0, B = default. ABBA, per-arm quiet gate.

## Prediction
- upload_ms 77 -> 15-25 ms/call, up_bytes 1.92 GB -> ~0.4 GB/call (B).
- ms/call -40..-60; C4 +8..+14% B over A per pair.
- byte identity b3d28506bea89b19 (the buffer holds the identical F32 bytes).
- falsifiers: up_bytes not below 0.6 GB (keys missed); B - A < +3% on a clean pair; any sha change.

## Observed (2026-12-07 05:59-06:05Z, lease held, every arm started quiet: ext reads 0, no other ds4-server, load1 3.5-5.1)
| arm | flags | C4 | ms/call | upload ms/call | up GB/call |
|---|---|---|---|---|---|
| 1 | A (WIDENED_BUF=0) | 8.574 | 461.4 | 53.56 | 1.93 |
| 2 | B | 9.495 | 416.3 | 9.35 | 0.32 |
| 3 | B | **9.619** | 411.0 | 10.16 | 0.32 |
| 4 | A (WIDENED_BUF=0) | 8.279 | 477.6 | 49.10 | 1.93 |
All four byte-identical, b3d28506bea89b19.

Reading: B over A +10.7% (1/2) and +16.2% (3/4), inside / above the predicted +8..+14%.
Upload 1.93 -> 0.32 GB/call and ~54 -> ~9 ms/call as predicted; encode_ms also fell
(66.6 -> 27.8 in arm 2's last call), because the 20 MiB / 10 MiB memcpy was being charged
inside the open-buffer window. New best C4: 9.619 (was 9.236, round 41).
Both pairs are one window; the mechanism (bytes copied) is load-independent and the
effect held in both orders, so it stays default-on; re-check at the next round's baseline.
Next: the remaining ~0.3 GB/call (encode_gather_kv KV rows, ~2 MB per slot-layer) and the
residual round trip (DEVICE-RESIDUAL step 2).
