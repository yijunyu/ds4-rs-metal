# Round 10 - the first Metal kernel

Written 2026-12-10, before the kernel is compiled.
This round ports the **IQ2_XXS 66-byte block dequantisation** to Metal and checks it against the
CPU oracle. It is the first GPU kernel on the Inkling path, and it is deliberately the smallest
one: the dequantisation is what the expert matvec's `-O` engines read, and if the GPU reproduces it
bit-for-bit there is a foundation for the matvec, the SITU pair and eventually the served graph.
It adds no served path; the KPI stays 0.000.

## What was read before predicting

- Round 9: the CPU session's 1019-token prefill floor is 1.03-4.47 h; the CPU is not the served
  route, so the Metal port is the next lever and this round starts it.
- `crates/ds4_engine/src/glm5_stream.rs::dequant_iq2_xxs` (the oracle, 66-byte block, 8 x 32 values,
  the 256-entry grid and the 128-entry sign table) and `layer_view.rs::f16_bits_to_f32`.
- Round 4/5: layer 0's `ffn_gate_up_exps.weight` is IQ2_XXS (the 40 sliding layers); the 8 global
  layers' experts are IQ2_S and are not in this round's scope.
- The device: M1 Ultra, 64 GPU cores, unified memory; the engine already compiles MSL pipelines
  through `metal` 0.29 (`glm5_metal.rs`).

## Prediction - flat, 0.000

**W1.** The Metal kernel's output for layer 0's first expert gate/up tensor matches
`dequant_iq2_xxs` with **max |diff| <= 1e-6**; the expectation is exactly 0, because the kernel is
the same arithmetic in the same order (f16 decode, `dl = d*(0.5+n)*0.25`, grid byte, sign). A
difference above 1e-5 means the port is wrong, not merely different.

**W2.** The kernel compiles, dispatches and completes on the M1 Ultra; the GPU time is **reported,
not witnessed** - a first kernel's launch overhead is not a prediction.

**W3.** The frozen reader still returns 0.000 with exit 0: no served path is added.

The direction stays **flat**. The round's value is the foundation, not the rate.

## Falsifiers

- **F1** max |diff| > 1e-5, or the lengths disagree;
- **F2** the MSL library or pipeline fails to compile, or the command buffer does not complete;
- **F3** the selected expert is not IQ2_XXS (the layer choice is wrong, so the oracle does not apply);
- **F4** the reader exits non-zero or returns a non-zero rate.
