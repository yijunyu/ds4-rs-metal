# Hybrid MoE cache plan (llama.cpp-informed)

Status: design, not implemented. The accepted Coder KPI is 6.031 tok/s
(165.81 ms/step, 256K, 3 x 128, byte-identical).

## What llama.cpp does

The current llama.cpp MoE cache is a hybrid of device-resident slots and
host-computed misses:

- one device buffer of cached experts per layer, plus a host **slot map**;
- the scheduler's copy callback uploads only the experts missing from that
  map when the map is copied to the device;
- the graph computes **cached experts first on the GPU**;
- **misses are computed from the host experts** into the same graph output,
  each path reading the other as zero;
- the two outputs are added before the down scale and the MoE tail.

The replacement policy is ClassLRU/CRF (8 classes, 128-token half-life,
floor(log2(CRF)) class, victim = max age / 2^class among experts not selected
by the current plan). Its important property for us is the **plan protection**:
an expert selected by the current six is never evicted, even if it is the LRU.

Sources:
- https://github.com/ggml-org/llama.cpp/blob/master/src/llama-moe-cache.h
- https://github.com/ggml-org/llama.cpp/blob/master/src/llama-moe-cache.cpp
- https://github.com/ggml-org/llama.cpp/blob/master/src/llama-graph.cpp
- https://github.com/ggml-org/llama.cpp/discussions/24528

## Our current path

`routed_moe_ids` keys a 72-slot pool by expert id, copies every miss into the
pool, then runs the pair + sum6 kernels over **all six** slots. The 55 ms
expert-slab copy is the cost this design tries to remove; the CRF policy alone
was ported and rejected (196.65 ms) because the policy is not the lever.

## Proposed integration

1. Keep the existing 72-slot device pool and LRU, but add **plan protection**
   (mark the six selected experts at `begin_plan`; never evict them).
2. In the cache branch, collect the hit slots and the miss experts separately.
   Copy only the hits' missing bytes as today; do not copy misses into the
   pool.
3. Submit the cached pair/sum6 first, with the miss slots' route weight set to
   zero so the GPU path produces only the cached contribution.
4. Compute the miss experts from the host:
   - gate/up -> SwiGLU -> down for each miss, using the existing
     `quantized_experts` dequant and f32 matvec;
   - apply the route weight and sum into a `missbuf`.
5. Add `missbuf` into the GPU output **before the MoE tail**. The tail is
   currently in the same command buffer, so this needs either:
   - a GPU add kernel that reads `obuf` and `missbuf` and writes `obuf`, then
     the tail; or
   - computing misses before the cached sum and adding them in the sum kernel.
6. Gate with `bench/v41_coder_round.py`: identical text, median below
   165.81 ms; otherwise roll back.

## Why it is not a one-round patch

- `encode_routed_moe` borrows its command buffer; the current tail is fused
  into that buffer. The cached/miss add must be ordered before the tail, so
  the caller needs two owned command buffers and a deferred down copy.
- The CPU miss path must reproduce the BF16 rounding of the GPU sum closely
  enough that the generated text is unchanged; that is a correctness gate,
  not a performance experiment.
- The host misses should overlap the cached GPU work; the current no-wait
  experiment showed that naive overlap creates GPU bubbles, so the split has
  to be measured, not assumed.

## Order of work

1. Plan-protected LRU (small, correctness + policy alignment).
2. Caller-owned pair/sum6 split with a deferred down copy: **measured and
   rejected** (223.11 ms median, 4.482 tok/s). The pair is too short and the
   extra wait dominates; the single command buffer stays.
3. CPU miss path and GPU add before the tail (the llama.cpp hybrid).
4. Four-slot/256K harness and the attention-output kernel rewrite.

## Measured before building it: the hit rate makes host misses a loss

The plan's premise is that misses are rare enough to compute on the host. The
served census now reports the counters (90.0% in this sample):

```text
experts: 216 hits / 24 misses (90.0% hit), slab 0.199 GiB
routed_moe  31.2 ms GPU   49.1 ms wall   440 disp
```

At 24 misses a token, the slab copy is 0.2 GiB (~10 ms at 20 GB/s), while host
misses would be ~960M MACs per token (24 experts x ~40M) -- tens of milliseconds
of CPU even with SIMD, against a GPU MoE of 31 ms. Trading a ~10 ms copy for a
~20 ms CPU matvec is not a win, and the earlier all-CPU path measured 0.362
tok/s (2.76 s/token) on this export, which is the same arithmetic without the
cache in front of it.

So the hybrid slot-map design is **not worth building at the current 90% hit
rate**. Its remaining value would be as a fallback for miss-heavy routing, not as
a lever on this workload. The MoE's cost is its GPU kernels (31 ms), which is the
kernel-parity problem, not a host-side structure.
