# Round 64 prediction — synchronisation, not the kernel, is the wall

## What round 63 established

With the ARM flags on, the control peaks at **5.43 tok/s at 16 threads**. One thread gives 1.90,
so sixteen threads buy 2.86x: **18% parallel efficiency**. Decode reaches **24.9 of 182 GB/s**,
23% of copy bandwidth at matched threads. The host is **not bandwidth-limited at decode**, and a
1.54x faster kernel bought only 1.14x at the peak.

Scaling that bad on a machine with **8 NUMA nodes** points at the barrier. All measurements so far
pinned to **nodes 0 AND 1** (80 cores), so 16 threads could be spread across two nodes and every
per-layer barrier crossed the interconnect.

## The exact threshold, derived from the control and locked here

The real model needs `Small >= 6.49`. From the control:

`Small = control_tok_s x (4.5813 / 3.8486) x d = control x 1.1904 x d`, with `d` the MoE gather
discount of 0.6-0.9.

| MoE discount d | control tok/s needed | gain needed over 5.43 |
|---|---|---|
| 0.9 (optimistic) | **6.06** | **1.12x** |
| 0.75 (middle) | **7.27** | **1.34x** |
| 0.6 (pessimistic) | **9.09** | **1.67x** |

**So the control must reach 6.06 tok/s for the target to survive at the optimistic end, and 9.09
at the pessimistic end.** Round 63 noted the pessimistic end is the likelier one, because decode
here is compute-bound and IQ2_XXS pays more dequantisation per byte than IQ4_XS.

## P1 — single-node pinning against two-node pinning

Same binary, same model, same thread counts, `--cpunodebind=0 --membind=0` (one node, 40 cores)
against the recorded `0,1`.

**Prediction: 1.10x to 1.45x at the matched peak.** Basis: a per-layer barrier across two NUMA
nodes costs an interconnect round trip per layer per token; Qwen3-8B has 36 layers, so at ~5
tok/s that is ~180 barriers a second, and removing a cross-node hop from each is a real but
bounded saving.

- **F1a** 1.10-1.45x -> cross-node synchronisation was a genuine share of the loss. If the peak
  lands at or above **6.06** the target survives at the optimistic end only.
- **F1b** below 1.05x -> the barrier cost is **intra**-node, the NUMA hypothesis is wrong, and
  the 18% efficiency has another cause. The lever is then elsewhere and this host's ceiling is
  near 5.4 tok/s on the control.
- **F1c** above 1.45x -> larger than a barrier argument supports; check that the single-node run
  did not simply get a quieter set of cores, by re-running the two-node arm immediately after.

## P2 — where the single-node peak sits in thread count

**Prediction: the peak moves UP in thread count relative to 16**, because cheaper barriers let
more threads pay for themselves, but stays **at or below 40** since that is the node's core count.
Band [16, 40].

## What would falsify the whole bandwidth story

If single-node pinning gives **no** gain and the rate stays near 5.4, then three independent
measurements agree that this host decodes at ~24 GB/s effective regardless of configuration,
against 182 GB/s of copy bandwidth. At that point the honest conclusion is that **910c replaces a
capacity wall with a synchronisation wall**, the target is missed on this host for a different
reason than on the Studio, and the campaign's answer is a measured ceiling rather than a hit.

## Instrument discipline

- the contrast is run in **one invocation per pinning** so core selection cannot drift between
  arms; the two-node arm is **re-run immediately after** the single-node arm as F1c's own control,
  rather than compared against numbers taken an hour earlier;
- `size` and `params` checked identical on every row, both arms;
- the box carries other tenants' multi-day jobs and the load average has moved between 25 and 50
  today, so a gain below ~1.05x is not distinguishable from tenancy noise and will not be claimed.
