# Round 47 prediction (written 2026-12-07 06:09Z, BEFORE measurement)

Policy: claude-opus-5.5.

## Cause
After round 46: 416 ms/call wall, 283 ms GPU. The 17.5 target needs <= 229 ms/call, below
the GPU time alone, so GPU work must shrink too. Which sites are far from the M1 Ultra's
bandwidth (~800 GB/s nominal, ~400-550 achieved by good matvecs) is unknown.

## Action (diagnostic)
ds4-cost-site gains wmib / wgbps (weight bytes bound through weight_buffer per site, / GPU
time). Two arms on ds4-server-r47: A = default; B = DS4_V41_CHAIN_B_DEVICE_IN=0 so that
routed_moe and the phase-A sites are charged to separate buffers.

## Prediction
- routed_moe (arm B) achieves < 200 GB/s on the bytes weight_buffer sees (expert bytes may
  bind through the slab and be under-counted -- then wmib is small and says so).
- attn_project achieves 150-300 GB/s.
- both arms b3d28506bea89b19; A within 9.2-9.7 C4 if the window is similar.
