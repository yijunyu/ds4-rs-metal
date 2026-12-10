# Round 15 - the last 8 layers' IQ4_XS down

Written 2026-12-10, before the kernel is compiled.
Round 14's census found the split: layers 0-39 carry IQ3_XXS down tensors, layers 40-47 carry
**IQ4_XS**. This round ports the IQ4_XS 136-byte block and checks the gate/up matvec and the full
expert FFN for layer 40 against the CPU oracle. With it, every layer's expert down has a GPU
kernel.

## What was read before predicting

- The CPU `dequant_iq4_xs` (read in full): d(2), scales_h u16(2..4), scales_l[4](4..8),
  qs[128](8..136); per ib the 6-bit `ls = (scales_l[ib/2] >> 4*(ib%2)) & 0xf | ((scales_h >>
  2*ib) & 3) << 4`; `dl = d*(ls-32)`; the 16 qs bytes give the low nibbles at positions j and the
  high nibbles at 16+j, through the 16-entry int8 `kvalues_iq4nl`
  (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113).
- The `KVALUES_IQ4NL_RAW` table is `pub(crate)`; the accessor follows the `iq2s_grid` pattern.
- Round 12: the SITU is verified; the FFN loop and buffers are reused. Round 14: the layer-40 gu
  passed the IQ2_XXS|IQ2_S check; its exact type prints this round.

## Prediction - flat, 0.000

**W1.** For layer 40's expert 0 and `x[i] = sin(0.017 i)`, the gate/up matvec (its actual IQ2_XXS
or IQ2_S) matches the CPU oracle at **max |diff| <= 1e-3, cosine >= 0.999999**.

**W2.** The full expert FFN for layer 40 - the gu matvec, the SITU and the **IQ4_XS down** -
matches the CPU oracle at **1e-3 / 0.999999** (expected ~2e-6 across the new type).

**W3.** The frozen reader still returns 0.000 with exit 0.

The direction stays **flat**. The value is the expert-type closure: after this, all 48 layers'
gate/up and down tensors have GPU kernels.

## Falsifiers

- **F1** the gate/up matvec max |diff| > 1e-2 or cosine < 0.99999;
- **F2** the FFN max |diff| > 1e-2 or cosine < 0.99999;
- **F3** the chosen layer's down is not IQ4_XS (the wrong layer) or the gate/up is neither type;
- **F4** the reader exits non-zero or returns a non-zero rate.
