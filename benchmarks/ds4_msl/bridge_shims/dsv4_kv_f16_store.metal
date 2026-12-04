// Bridge shim for `ds4_dsv4_kv_f16_store` and its K-merged twin.
//
// THE PIPELINE THE SERVER PRELOADS BUT NO SOURCE DEFINED. Startup printed
// "preload symbol ds4_dsv4_kv_f16_store not found in emitted or bridge lib",
// and the first prefill then faulted with "ds4_dsv4_kv_f16_store pipeline not
// loaded" through four recovery attempts to an HTTP 500: the f16 KV path names
// a kernel the tree never carried. The fp8 sibling
// (`dsv4_kv_fp8_store.metal`) is the model for the ABI.
//
// Writes one slot of the f16 KV cache: a plain FP16 round-trip on the whole row
// — the n_nope prefix and the n_rot rope tail — matching antirez
// `kv_cache_push_raw` and the CPU `f16_round_trip_f32`, the same contract the
// fp8 shim's tail uses.
//
// Encoder contract (single):
//   buffer(0): cache    float*       (raw_cap * row floats)
//   buffer(1): row      const float* (row floats)
//   buffer(2): n_nope   uint32
//   buffer(3): n_rot    uint32
//   buffer(4): slot     uint32
//
// Dispatch: 1 threadgroup, max((n_nope + n_rot)/64, 1) threads (<=1024).

#include <metal_stdlib>
using namespace metal;

kernel void ds4_dsv4_kv_f16_store(
    device float       * cache     [[buffer(0)]],
    device const float * row       [[buffer(1)]],
    constant uint      & n_nope    [[buffer(2)]],
    constant uint      & n_rot     [[buffer(3)]],
    constant uint      & slot      [[buffer(4)]],
    uint tid                       [[thread_position_in_threadgroup]],
    uint tg_size                   [[threads_per_threadgroup]])
{
    uint row_stride = n_nope + n_rot;
    uint base = slot * row_stride;
    for (uint i = tid; i < row_stride; i += tg_size) {
        cache[base + i] = (float)((half)row[i]);
    }
}

// K-merged variant: stores K consecutive slots in a SINGLE dispatch, one
// threadgroup per slot (grid.x = k), the same shape as
// `ds4_dsv4_kv_fp8_store_k`.
//
// Encoder contract:
//   buffer(0): cache      float*        (raw_cap * row_stride floats)
//   buffer(1): rows       const float*  (K * row_stride floats)
//   buffer(2): n_nope     uint32
//   buffer(3): n_rot      uint32
//   buffer(4): base_slot  uint32
//
// Dispatch: grid (K, 1, 1) threadgroups x (max(row_stride/64, 1), 1, 1)
// threads (<=1024).
kernel void ds4_dsv4_kv_f16_store_k(
    device float       * cache     [[buffer(0)]],
    device const float * rows      [[buffer(1)]],
    constant uint      & n_nope    [[buffer(2)]],
    constant uint      & n_rot     [[buffer(3)]],
    constant uint      & base_slot [[buffer(4)]],
    uint tid                       [[thread_position_in_threadgroup]],
    uint tg_size                   [[threads_per_threadgroup]],
    uint k                         [[threadgroup_position_in_grid]])
{
    uint row_stride = n_nope + n_rot;
    uint base = (base_slot + k) * row_stride;
    device const float * row = rows + k * row_stride;
    for (uint i = tid; i < row_stride; i += tg_size) {
        cache[base + i] = (float)((half)row[i]);
    }
}
