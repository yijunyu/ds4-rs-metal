# Round 45 prediction (written 2026-12-07 05:46Z, BEFORE measurement)

Policy: claude-opus-5.5.

## Cause
Round 44's best arm is 471 ms/call wall against 284 ms GPU-busy: ~187 ms/call of host time
with the GPU idle. Step 2 of DEVICE-RESIDUAL (overlap the next layer's encode with chain B)
is a restructure of the ~1900-line layer loop; before paying for it, find out what the
187 ms actually is.

## Action (diagnostic, no behaviour change)
New cost line ds4-cost-host: encode / upload / readback / allocation / drain time and counts
per call. One arm of the round-44 default config (CHAIN_B_DEVICE_IN on), binary
ds4-server-r45, quiet-gated. Output must stay b3d28506bea89b19.

## Prediction
- encode_ms (open -> commit across all buffers) is the largest named term, 60-120 ms/call;
  upload + readback + alloc together < 25 ms/call.
- if instead alloc or upload is > 40 ms/call, that is a cheaper lever than the restructure
  and round 46 goes there.
- C4 within the round-44 B band (8.2-8.4) if the window is similar.
