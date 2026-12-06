# v41-prefill round 32 -- prediction (written before measuring, 2026-12-06)

The v6 gate: of the 315 ms a prefill token costs, how much is the GPU busy?

## The premise, read from the source rather than inferred

`ds4_server/src/gen.rs` calls `session.prefill(&prompt)` in eight places, and

```rust
pub fn prefill(&mut self, tokens: &[i32]) -> Result<&[f32]> {
    for t in tokens { self.step(*t)?; }
}
```

So a served prefill is **1019 sequential single-token steps**, each walking 43
layers -- 43,817 layer-steps -- with **no batching at all**. 321,032.9 ms / 1019
= **315 ms a token**. The function's own comment says it: "A long prompt
therefore costs a prompt's worth of decode steps."

This also settles round 23, where `DS4_V41_COST=1` printed nothing. `print_cost`
sits in a **batched** function -- it reports `slots={n_tokens}` and
`batch_chain_*_layers` -- that a served prefill never enters. Not a report in the
wrong place: a path that never runs.

And `step` opens with `bridge.reset_cost()`, so the counters are cleared every
token and nothing has ever accumulated across a prefill. That is why this split
has never been read.

## Design

Accumulate, across steps, what the bridge ALREADY measures correctly: `gpu_ns`
from Metal's `GPUEndTime - GPUStartTime` -- GPU-busy, not wall clock --
`command_buffers`, `host_charges`, and the step's own wall time. Report every 128
steps, on the path that actually runs.

Nothing new is being timed. The existing instrument was simply never read across
a phase, which is the same shape as `arm_uncached` already existing for
`F_NOCACHE` and `nocache_stats` never being printed on the served path.

## Prediction

LEVEL round: magnitude and delta both LEVELS.

- metric: GPU-busy as a fraction of per-step wall during prefill. magnitude
  **0.20**, band 0.10-0.40.
- basis: this repo has already measured V4.1 **decode** as host-bound with the
  GPU working ~15% of the time, and prefill is the SAME per-position path by the
  comment above. So the prior is a strong one from a measurement, not a guess --
  but it is a prior about decode, and prefill's steps are 315 ms against decode's
  ~1900 ms, so they are not the same workload even on the same path.
- falsifiers, meanings fixed now:
  - **GPU-busy above 0.70**: the engine is GPU-bound and the lever is kernel
    efficiency, not scheduling. Per the v6 stop clause the campaign stops, because
    that would be this framing wrong for the THIRD time -- first storage, then
    I/O-path, then scheduling -- and a third miss means I should stop reframing
    and hand over what is measured.
  - GPU-busy below 0.05: for 43 layers of matmuls per step that is implausibly
    low, so suspect the accumulation rather than celebrate it -- most likely
    `gpu_ns` is itself per-command-buffer and reset somewhere I have not found.
  - `cbs/step` at or near 1: the single-buffer encoder is working and the cost is
    INSIDE one command buffer, so dispatch-count arguments do not apply and the
    lever would be what that buffer contains.
  - `cbs/step` in the tens: dispatch and submission overhead is structurally
    implicated, 1019 times over, and batching tokens is the named successor.
  - KPI outside the family's +-2.2% of 260.9: instrument-perturbed, void. Two
    atomics and one clock read per step, against a 315 ms step, should be
    unmeasurable -- if it is not, that is itself worth knowing.
- not claimed: that prefill CAN be batched. The source comment asserts V4.1's
  compressed-KV and indexer caches are built per position, which is a design
  claim I have not verified; even if the caches must be sequential, the MoE
  expert matmuls for 1019 tokens might not be. Establishing that is a separate
  round and probably a separate contract.
