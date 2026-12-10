# Round 11 - the expert matvec fuses the dequant

Written 2026-12-10, before the kernel is compiled.
Round 10 proved the IQ2_XXS dequantisation is bit-exact on Metal. This round adds the arithmetic
that makes it useful: the **fused gate/up matvec**, one thread per output row, dequantising the
row's 18 blocks in place and accumulating the dot with a hidden vector. It is still one expert and
one synthetic vector; it is the shape the served expert path needs.

## What was read before predicting

- Round 10: `dequant_iq2_xxs` matches the Metal kernel bit-for-bit on layer 0 expert 0 (82,944
  blocks, 21,233,664 values); the grid and sign tables are exported as `iq2xxs_tables()`.
- The tensor layout: the `ffn_gate_up_exps.weight` rows are contiguous along `ne[0]` = 4608, so a
  row is 18 IQ2_XXS blocks (1,188 B) and the expert slice's row `r` starts at `r * 18 * 66`.
- Round 4/5: the CPU oracle's dot is an f32 accumulation in index order; the GPU kernel uses the
  same order (block, ib32, k, ii), so the only difference left is the compiler's FMA contraction,
  which is a few ulp of the product, not a different formula.

## Prediction - flat, 0.000

**W1.** For layer 0 expert 0 and the deterministic `x[i] = sin(0.017 i)`, the 4,608 gate/up outputs
match the CPU oracle (dequantise, then the row dot) with **max |diff| <= 1e-3** and **cosine >=
0.999999**. The expected difference is ~1e-6 relative (FMA); anything above 1e-2 or a cosine below
0.99999 is a wrong kernel, not rounding.

**W2.** The kernel compiles, dispatches and completes; the GPU time is **reported, not witnessed**.

**W3.** The frozen reader still returns 0.000 with exit 0.

The direction stays **flat**. The value is the first GPU arithmetic that reads the expert stream
the way the served path will.

## Falsifiers

- **F1** max |diff| > 1e-2 or cosine < 0.99999;
- **F2** the MSL library or pipeline fails, or the command buffer does not complete;
- **F3** the expert is not IQ2_XXS, or `rows * 18 * 66 != bytes.len()`;
- **F4** the reader exits non-zero or returns a non-zero rate.
