# Round 14 - the global layers' IQ2_S gate/up on Metal

Written 2026-12-10, before the kernel is compiled.
Round 12 found the down is IQ3_XXS. This round ports the other expert type: the **IQ2_S 82-byte
block** used by the 8 global-attention layers' fused gate/up tensors, and checks both the gate/up
matvec and the full expert FFN for a global layer against the CPU oracle. With it, every layer's
gate/up type (IQ2_XXS on 40 sliding layers, IQ2_S on 8 global ones) has a GPU kernel.

## What was read before predicting

- The CPU `dequant_iq2_s` (read in full): d(2), qs[64](2..66), qh[8](66..74), scales[8](74..82);
  per ib32 the scales' low/high nibbles give `d*(0.5+nibble)*0.25` for the two 16-value halves;
  each 8-value group's 1024-entry index is `qs[4*ib32+l]` plus two high bits of `qh[ib32]` at
  `8-2l`; the sign byte is `qs[32+4*ib32+l]` and the grid's 8 bytes are read as unsigned.
- `iq2s_grid_tbl` is the 1024-entry u64 grid; `iq2xxs_grid`'s accessor pattern gives the shape of
  the new `iq2s_grid()` accessor.
- Round 12: the SITU and the IQ3_XXS down are verified; the FFN's loop and buffers are reused.
- The shape's `is_global` (public) names the 8 layers; the probe will print them.

## Prediction - flat, 0.000

**W1.** For the first global layer's expert 0 and `x[i] = sin(0.017 i)`, the IQ2_S gate/up matvec
(4,608 rows) matches the CPU oracle at **max |diff| <= 1e-3, cosine >= 0.999999** (expected ~2e-6;
the same arithmetic, FMA only).

**W2.** The full expert FFN for that layer and expert (IQ2_S gate/up, SITU, IQ3_XXS down) matches
the CPU oracle at **1e-3 / 0.999999**.

**W3.** The frozen reader still returns 0.000 with exit 0.

The direction stays **flat**. The value is the expert-type closure: after this, all 48 layers'
gate/up and down tensors have GPU kernels.

## Falsifiers

- **F1** the gate/up matvec max |diff| > 1e-2 or cosine < 0.99999;
- **F2** the FFN max |diff| > 1e-2 or cosine < 0.99999;
- **F3** the chosen layer's gate/up is not IQ2_S (the wrong layer) or the down is not IQ3_XXS;
- **F4** the reader exits non-zero or returns a non-zero rate.
