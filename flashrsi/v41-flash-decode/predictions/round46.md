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
