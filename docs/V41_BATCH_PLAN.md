# V4.1 B-way decode: surface, blocker, first step

**Why this is the next mechanism.** The reference's 24.8 tok/s is per request,
and at B=4 it costs it 2.6x a single step and buys 1.56x aggregate. Our
four-slot reader measures an aggregate equal to the per-slot rate (5.843 vs
5.913), i.e. the worker serialises, and 708 of its 771 s is four prefills.
Nothing in the per-kernel space is left: the q5_K kernel is at ~190 GB/s device
time after the algebra rewrite, and NSG=4 and NR0=1/4 have all been priced and
rejected. A B-way step is the only lever left that changes the shape of the
work rather than the constant.

**What exists.** `crates/ds4_metal/src/batched_decode.rs` is a working B-way
driver for the DS4-Flash composed model: per-sequence KV rings, one FFN pass
over B rows, attention dispatched per sequence. It cannot be reused directly --
V4.1's step is `v41_step::decode_step`, with compressed KV, a per-layer
indexer, an engram supplier that advances one position per call, and HC tensors.

**What V4.1 needs, in order.**

1. *State.* `V41DecodeSession` already owns one `V41State`; the batched driver
   needs B of them plus B positions. No structural change.
2. *Dense stages.* The q5_K/Q8_0 matvec kernels already take `n_tokens` and
   index by `tgpig.y`, so the dense work can run with `n_tokens = B` and one
   `[B, d]` activation buffer. This is the cheap half.
3. *Attention.* `encode_attention_decode_heads` takes one sequence; B
   sequences mean B dispatches per layer into the same command buffer, exactly
   as `batched_decode.rs` does for DS4-Flash.
4. *MoE.* This is the blocker. `encode_routed_moe` takes host `selected` ids and
   `x: &[f32]`, and the expert-slab copy is host work. At B=4 the four routes
   must be gathered into one union, the union copied once (not 4x), and a device
   slot map uploaded so one MoE dispatch maps B rows onto their experts. That is
   the graph-level add the handoff names, and it is what makes batching pay:
   with 4x slab copies the MoE half scales linearly and the win shrinks to the
   dense stages only.

**First implementable step (one round).** Make `decode_step` loop over B tokens
for the dense stages with `n_tokens = B` while attention stays per sequence, and
leave the MoE as-is (4x slab). Measure the four-slot aggregate against 4x serial.
This prices the cheap half honestly: if seven-tenths of the step does not
amortise, the slot-map project is not worth starting. Gate: per-slot text
identical to the single-stream fixture, aggregate stated end-to-end, and a
two-batch repeat.

**Out of scope here.** Batched prefill. It shares the machinery but the model's
compressed-KV and indexer caches are built by the per-position path; a batched
prompt pass is a separate project and is what a four-slot serving rate actually
needs (708 of 771 s).
