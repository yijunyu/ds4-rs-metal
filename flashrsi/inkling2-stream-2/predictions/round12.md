# Round 12 - the global layer's dynamic convolution taps

Written 2026-12-11, before the code is compiled. Round 11 closed the global
input front end (mix rel 6.403e-7, norms 1.907e-6, projections 9.5e-6-2.0e-5,
all cosine 1.0). The next global-only mechanism is the **input-dependent
convolution**: on full-attention layers K and V are convolved with a static
4-tap kernel plus taps projected from the same normed rows
(`attn_k_conv_proj`/`attn_v_conv_proj`, 4 x 8 values per token), and the output
scale becomes `1/sqrt(2*4+1)`. The tau scaling is applied after the clips and
is CPU scalar arithmetic in the chain; this round covers the taps and the
dynamic convolution.

## What was read before predicting

`llama.cpp` `src/models/inkling2.cpp`: `Kcur = convolve(wk(inputs[1]),
attn_k_conv, is_swa ? nullptr : attn_k_conv_proj * inputs[1], ...)` and the same
for V from `inputs[2]`; the dynamic branch adds `tap(lag,h) * cur[t-lag]` over
the head's channels and scales by `1/sqrt(2*n_conv+1)`. The probe's layer-0
tests registered the dynamic kernel bands on synthetic taps: FMA oracle 1e-6
and separate-rounding reference 1e-4. The taps vector's order is `lag +
n_conv*h` per token (the tensor is {n_embd, n_conv*n_head_kv}).

## Prediction

The KPI is flat at 0.000 (no served path is added).

- **W1** the K taps (`blk.5.attn_k_conv_proj` x the normed k rows, 32 values
  per token) against the CPU dot: max |diff| <= 1e-3, cosine >= 0.999999.
- **W2** the V taps the same.
- **W3** the dynamic K convolution on the GPU's k rows and the GPU's taps,
  against `convolve(..., Some(taps), ...)`: max |diff| <= 1e-4.
- **W4** the dynamic V convolution the same.
- **W5** the frozen reader prints 0.000 and exits 0.
- Instrument: `--global-in --layer 5 --tokens 100,...,800`.

The conv weights and taps are layer-5 tensors; the kernel is the one layer 0
registered (the 8-token set has a zero past, as there). The tau scaling, the
full-causal scores, the block, the tail and the MoE of a global layer remain
round 13's subject with the whole-layer witness.

## Falsifiers

- **F1** a tap or convolution band miss -> the dynamic branch or a layer-5
  tensor is misread.
- **F2** `attn_k_conv_proj`/`attn_v_conv_proj` is missing or not F32-shaped.
- **F3** the layer is not global.
- **F4** the reader exits non-zero or prints anything but 0.000.

## What this round is not

Not the tau scaling, the scores, the block, the tail or the MoE of a global
layer; not the whole global layer; not the 48-layer loop; not the served path.
