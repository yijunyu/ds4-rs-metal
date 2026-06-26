#include <metal_stdlib>
using namespace metal;

// GPU RoPE for single-token decode: applies rotary position embedding in-place.
// Dispatched per head: gid = head index, threads within head handle dimensions.
// x is (num_heads, head_dim) contiguous. Modifies x in place.
kernel void rope_decode(
    device float* x           [[buffer(0)]],   // (num_heads * head_dim,) — modified in place
    constant uint& num_heads  [[buffer(1)]],
    constant uint& head_dim   [[buffer(2)]],
    constant uint& position   [[buffer(3)]],
    constant float& theta     [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    uint total_pairs = num_heads * (head_dim / 2);
    if (gid >= total_pairs) return;

    uint head = gid / (head_dim / 2);
    uint i = gid % (head_dim / 2);

    float freq = 1.0f / pow(theta, 2.0f * float(i) / float(head_dim));
    float angle = float(position) * freq;
    float cos_a = cos(angle);
    float sin_a = sin(angle);

    uint base = head * head_dim + 2 * i;
    float x0 = x[base];
    float x1 = x[base + 1];
    x[base]     = x0 * cos_a - x1 * sin_a;
    x[base + 1] = x0 * sin_a + x1 * cos_a;
}

// Fused Q+K RoPE: applies RoPE to both Q and K vectors in one dispatch.
// First nh*(dh/2) threads handle Q, next nkv*(dh/2) handle K.
kernel void rope_decode_qk(
    device float* q           [[buffer(0)]],   // (num_heads * head_dim,)
    device float* k           [[buffer(1)]],   // (num_kv_heads * head_dim,)
    constant uint& num_heads  [[buffer(2)]],   // Q heads
    constant uint& num_kv_heads [[buffer(3)]], // K heads
    constant uint& head_dim   [[buffer(4)]],
    constant uint& position   [[buffer(5)]],
    constant float& theta     [[buffer(6)]],
    uint gid [[thread_position_in_grid]])
{
    uint q_pairs = num_heads * (head_dim / 2);
    uint k_pairs = num_kv_heads * (head_dim / 2);
    uint total = q_pairs + k_pairs;
    if (gid >= total) return;

    bool is_k = (gid >= q_pairs);
    uint local_gid = is_k ? (gid - q_pairs) : gid;
    uint nh = is_k ? num_kv_heads : num_heads;
    device float* x = is_k ? k : q;

    uint head = local_gid / (head_dim / 2);
    uint i = local_gid % (head_dim / 2);

    float freq = 1.0f / pow(theta, 2.0f * float(i) / float(head_dim));
    float angle = float(position) * freq;
    float cos_a = cos(angle);
    float sin_a = sin(angle);

    uint base = head * head_dim + 2 * i;
    float x0 = x[base];
    float x1 = x[base + 1];
    x[base]     = x0 * cos_a - x1 * sin_a;
    x[base + 1] = x0 * sin_a + x1 * cos_a;
}

// Copy a single vector (head_dim floats) into KV cache at given position.
// Cache layout: (num_kv_heads, max_seq, head_dim)
// Source layout: (num_kv_heads, head_dim) contiguous
// One thread per float.
kernel void kv_cache_update(
    device const float* src   [[buffer(0)]],   // (num_kv_heads * head_dim,)
    device float* cache       [[buffer(1)]],   // (num_kv_heads, max_seq, head_dim)
    constant uint& num_heads  [[buffer(2)]],
    constant uint& max_seq    [[buffer(3)]],
    constant uint& head_dim   [[buffer(4)]],
    constant uint& position   [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = num_heads * head_dim;
    if (gid >= total) return;

    uint head = gid / head_dim;
    uint d = gid % head_dim;

    uint src_idx = head * head_dim + d;
    uint dst_idx = head * max_seq * head_dim + position * head_dim + d;
    cache[dst_idx] = src[src_idx];
}

// Fused K+V cache update: writes both K and V vectors in one dispatch
kernel void kv_cache_update_kv(
    device const float* k_src  [[buffer(0)]],  // (num_kv_heads * head_dim,)
    device const float* v_src  [[buffer(1)]],  // (num_kv_heads * head_dim,)
    device float* k_cache      [[buffer(2)]],  // (num_kv_heads, max_seq, head_dim)
    device float* v_cache      [[buffer(3)]],  // (num_kv_heads, max_seq, head_dim)
    constant uint& num_heads   [[buffer(4)]],
    constant uint& max_seq     [[buffer(5)]],
    constant uint& head_dim    [[buffer(6)]],
    constant uint& position    [[buffer(7)]],
    uint gid [[thread_position_in_grid]])
{
    uint per_cache = num_heads * head_dim;
    uint total = per_cache * 2;
    if (gid >= total) return;

    bool is_v = (gid >= per_cache);
    uint local_gid = is_v ? (gid - per_cache) : gid;

    uint head = local_gid / head_dim;
    uint d = local_gid % head_dim;

    uint src_idx = head * head_dim + d;
    uint dst_idx = head * max_seq * head_dim + position * head_dim + d;

    if (is_v) v_cache[dst_idx] = v_src[src_idx];
    else      k_cache[dst_idx] = k_src[src_idx];
}
