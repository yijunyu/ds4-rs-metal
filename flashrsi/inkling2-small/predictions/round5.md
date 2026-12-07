# inkling2-small round 5 -- a DERIVATION, not a measurement

Labelled as a derivation on purpose. Nothing here was measured in round 5; it is computed
from quantities measured in rounds 1-4 and from the engine's own reported limits. The last
round said the next step must compute the bound rather than try another switch, and this is
that computation.

## The quantities, each with where it came from

| quantity | value | source |
|---|---|---|
| model total | 190.6 GB | the five shards, byte-verified: 190,584,243,104 |
| experts per layer | 384 x 8.2 MB = **3.15 GB** | GGUF header: 384 experts, 4608 x 2304 x 3 at ~2.06 bpw |
| experts, all layers | 48 x 3.15 = **151 GB** | same, 48 blocks |
| non-expert remainder | 190.6 - 151 = **39.6 GB** | difference |
| Metal working set limit | **115448.73 MB** | ggml_metal_device_init, the engine's own line |
| host RAM | 128 GB | the machine |

A cross-check that the expert arithmetic is right: active bytes per token are 8 experts x
8.2 MB x 48 layers = 3.15 GB, the same number as one layer's experts, because 384/8 = 48 =
the block count. Two independent routes to 3.15 GB.

## The derivation

`--n-cpu-moe N` puts the experts of the first N layers on the CPU and leaves the rest on the
GPU:

- CPU holds `N x 3.15` GB
- GPU holds `(48 - N) x 3.15 + 39.6` GB
- **their sum is 151 + 39.6 = 190.6 GB for every N**

On Apple Silicon the CPU and the GPU share one physical memory. The 115448.73 MB Metal
figure is a cap on the GPU's share of the same 128 GB, not a second pool. **Round 4 measured
this directly**: moving the experts to the CPU side drove pages free down to about 14 MB just
as a Metal allocation would, because it was the same memory.

So no value of N makes the total fit. **Placement cannot change a sum, and the sum is the
binding constraint.** `--n-cpu-moe` is excluded without running it.

## What this closes, and what it leaves

Closed: **every placement configuration of llama.cpp on this host.** Full GPU fails (round
2, first command buffer out of memory), full CPU fails (round 4, host allocation), and every
split fails by the sum above.

Also excluded by the same arithmetic: **UD-IQ1_S at 171.7 GB**, the smallest quantisation
offered for this model, which is still above 128 GB.

What remains, and none of it is a flag:

1. **A streaming engine.** The retired DeepSeek-V4.1-Flash engine held a 145 GiB model on
   this same 128 GB machine by never making it resident -- explicit 4 MiB region reads and an
   expert cache on a budget. That is an engine property, and `inkling2` is not implemented
   there.
2. **A host with more memory.**
3. **A different model.** Inkling-2-Mini is 8.1 GB, fits, and already has a capability
   reading here: 19 of 20 with no wrong answers.

## Consequence for the campaign's question

The user's question was whether Inkling-2-Small is as capable as the retired
DeepSeek-V4.1-Flash, on capability and on speed, on m1u. **The speed axis is not measurable
on m1u with llama.cpp, and that is now a derived result rather than a pending task.** The
capability axis has the same obstacle for the same reason: a model that cannot be made
resident cannot answer twenty prompts either.

This is a decision point for the operator, not something to pick unilaterally.
