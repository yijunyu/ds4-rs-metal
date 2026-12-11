# Round 11 - the global input stage with the mix gate relative

Written 2026-12-11, before the relative run. Round 10 added the global input
stage and its W1 missed the registered 2e-5 absolute band at **2.289e-5 with
cosine exactly 1.000000000**; the band came from round 21's constructed 9-state
set, and layer 5's real residual states are larger. The instrument also aborted
at the first gate, so W2-W6 never ran. This round re-registers the mix gate as
the relative max (round 9's form, with round 10's measurement as the basis) and
collects every witness before failing, so the norms and projections are measured
in the same run.

## Prediction

The KPI is flat at 0.000 (no served path is added).

- **W1** the nq=3 mix vs `mix_states`: relative max <= 5e-5,
  cosine >= 0.999999 (absolute printed for the record).
- **W2** the three input norms on the GPU rows vs `rms_norm_w`: max |diff| <= 1e-5.
- **W3-W6** q, k, v, rel projections on the split rows vs the CPU
  dequantise-then-dot oracle: max |diff| <= 1e-3, cosine >= 0.999999.
- **W7** the frozen reader prints 0.000 and exits 0.
- Instrument: `--global-in --layer 5 --tokens 100,...,800`.

The expected relative mix is ~1e-7-1e-6 (round 10's 2.289e-5 over a mix
magnitude of O(10-100)); the expected projection numbers are the campaign's
5e-6-5e-5 range. The norms are the same kernel as the sliding chain's.

## Falsifiers

- **F1** the relative mix > 5e-5 or cosine < 0.999999 -> the global input
  stage is not faithful, or the relative instrument is still wrong.
- **F2** a norm or projection band misses -> a real tensor or kernel is
  misread at layer 5.
- **F3** the reader exits non-zero or prints anything but 0.000.

## What this round is not

Not the dynamic convolution taps, the tau scaling, the block, the tail or the
MoE of a global layer; not the 48-layer loop; not the served path.
