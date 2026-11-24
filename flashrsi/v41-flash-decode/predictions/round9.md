# Round 9 plan and prediction (written 2026-11-24, BEFORE code or measurement)

Policy: claude-opus-5.5. Direction: the user's "event tensor" redirect -- move the
data-dependent part of the step (which experts a token reads) onto the device so
a layer no longer needs a host round trip, and the step can be encoded as one or
two submissions with GPU-side ordering.

What the code says today (v41_bridge.rs, encode_routed_moe):
- The routed MoE kernels are already id-indexed (mul_mv_id: the kernel reads the
  expert ids from a buffer and offsets by id * nb02), so the ADDRESSING can be
  device-side as-is.
- What forces the host round trip is the WEIGHT PATH: by default the six selected
  experts are COPIED into a slab (DS4_V41_MOE_SLAB, default on) or looked up in an
  expert-id-keyed cache (DS4_V41_EXPERT_CACHE, slots/layer), and both need the
  router's selection on the host to know what to copy and how to renumber ids.
- The no-copy alternative already exists (DS4_V41_MOE_SLAB=0: bind a window over
  the whole expert tensor and let the kernel index into it) and was measured 3.46x
  SLOWER on UD-IQ1_S (routed_moe 85.6 vs 2.65 ms a layer): the GPU read the
  file-backed mapping at an effective 0.49 GB/s, while the same bytes pread at
  ~7 GB/s. The V4.1 bridge never pins those mappings resident (no MTLResidencySet
  on this path; macos.rs has one for the older engine).

Cause: "the routed MoE needs the selection on the host because GPU reads of the
un-pinned file-backed expert mapping are slow, so the experts are copied into a
host-managed slab/cache instead".

Candidate (step 1, measurement before rewiring): pin the Coder export's expert
tensors resident with an MTLResidencySet (requestResidency once at load), then
A/B routed_moe on the no-copy whole-tensor path against the slab/cache path,
in-process, alternated.

Prediction:
- With residency pinned, no-copy routed_moe <= 1.2x the cache path a layer
  (from 32x unpinned on IQ1_S), bit-identical (same kernel, same bytes).
- If it stays > 2x, residency is not the cause (the slowness is GPU page-table /
  TLB cost on a 67 GB mapping), and the event-tensor step needs a different
  expert source (e.g. a device-resident private copy of the hot experts).
- Only if the prediction holds: step 2 drops the host selection readback and
  chains router -> routed MoE -> tail on the device, then step 3 encodes a whole
  layer (then a whole token) per submission.

Needs: a stop window (pinning ~67 GB of expert pages resident does not fit beside
:8017's 70 GB, which maps the same files).
