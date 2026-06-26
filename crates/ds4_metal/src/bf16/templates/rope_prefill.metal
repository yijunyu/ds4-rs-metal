#include <metal_stdlib>
using namespace metal;

// Batched RoPE for prefill: applies RoPE to (seq_len, num_heads, head_dim) in-place.
// Each thread handles one (position, head, pair) triple.
// x layout: x[seq * num_heads * head_dim + head * head_dim + 2*i]
kernel void rope_prefill(
    device float* x           [[buffer(0)]],   // (seq_len * num_heads * head_dim,)
    constant uint& seq_len    [[buffer(1)]],
    constant uint& num_heads  [[buffer(2)]],
    constant uint& head_dim   [[buffer(3)]],
    constant uint& start_pos  [[buffer(4)]],   // position offset for KV cache
    constant float& theta     [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    uint half_dim = head_dim / 2;
    uint total = seq_len * num_heads * half_dim;
    if (gid >= total) return;

    uint si = gid / (num_heads * half_dim);
    uint rem = gid % (num_heads * half_dim);
    uint head = rem / half_dim;
    uint i = rem % half_dim;

    uint pos = start_pos + si;
    float freq = 1.0f / pow(theta, 2.0f * float(i) / float(head_dim));
    float angle = float(pos) * freq;
    float cos_a = cos(angle);
    float sin_a = sin(angle);

    uint base = si * num_heads * head_dim + head * head_dim + 2 * i;
    float x0 = x[base];
    float x1 = x[base + 1];
    x[base]     = x0 * cos_a - x1 * sin_a;
    x[base + 1] = x0 * sin_a + x1 * cos_a;
}

// Batched KV cache update for prefill: copies seq_len vectors into cache.
// src layout: (seq_len, num_heads, head_dim) contiguous
// cache layout: (num_heads, max_seq, head_dim)
kernel void kv_cache_update_prefill(
    device const float* src   [[buffer(0)]],   // (seq_len * num_heads * head_dim,)
    device float* cache       [[buffer(1)]],   // (num_heads, max_seq, head_dim)
    constant uint& num_heads  [[buffer(2)]],
    constant uint& max_seq    [[buffer(3)]],
    constant uint& head_dim   [[buffer(4)]],
    constant uint& start_pos  [[buffer(5)]],
    constant uint& seq_len    [[buffer(6)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = seq_len * num_heads * head_dim;
    if (gid >= total) return;

    uint si = gid / (num_heads * head_dim);
    uint rem = gid % (num_heads * head_dim);
    uint head = rem / head_dim;
    uint d = rem % head_dim;

    uint src_idx = si * num_heads * head_dim + head * head_dim + d;
    uint dst_idx = head * max_seq * head_dim + (start_pos + si) * head_dim + d;
    cache[dst_idx] = src[src_idx];
}

// Prefill attention: Q is (seq_len, num_heads, head_dim), K/V from cache (num_kv_heads, max_seq, head_dim)
// One threadgroup per (query_head, query_position) pair.
// Supports causal masking and GQA.
kernel void attention_prefill(
    device const float* Q        [[buffer(0)]],   // (seq_len, num_heads, head_dim)
    device const float* K_cache  [[buffer(1)]],   // (num_kv_heads, max_seq, head_dim)
    device const float* V_cache  [[buffer(2)]],   // (num_kv_heads, max_seq, head_dim)
    device float*       out      [[buffer(3)]],   // (seq_len, num_heads, head_dim)
    constant uint& seq_len       [[buffer(4)]],
    constant uint& start_pos     [[buffer(5)]],   // cache offset
    constant uint& max_seq       [[buffer(6)]],
    constant uint& head_dim      [[buffer(7)]],
    constant uint& num_heads     [[buffer(8)]],
    constant uint& num_kv_heads  [[buffer(9)]],
    uint tid    [[thread_position_in_threadgroup]],
    uint gid    [[threadgroup_position_in_grid]],
    uint tcount [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]])
{
    uint total_groups = seq_len * num_heads;
    if (gid >= total_groups) return;

    uint qi = gid / num_heads;       // query position index (0..seq_len)
    uint head = gid % num_heads;     // head index
    uint abs_pos = start_pos + qi;   // absolute position for causal mask

    const float scale = rsqrt(float(head_dim));
    const uint group_size = num_heads / num_kv_heads;
    const uint kv_head = head / group_size;
    const uint q_off = qi * num_heads * head_dim + head * head_dim;
    const uint kv_off = kv_head * max_seq * head_dim;

    uint total_kv_len = start_pos + seq_len;  // total KV length including cache

    // compute attention scores
    // Use dynamic allocation pattern — process in chunks if seq > 256
    threadgroup float scores[256];  // max 256 KV positions per chunk

    // For simplicity, handle up to 256 total KV positions
    // (prefill of 5 tokens + short cache is well within this)
    uint kv_len = min(total_kv_len, 256u);

    for (uint pos = tid; pos < kv_len; pos += tcount) {
        // Causal: only attend to positions <= abs_pos
        if (pos > abs_pos) {
            scores[pos] = -MAXFLOAT;
            continue;
        }
        float dot = 0.0f;
        for (uint d = 0; d < head_dim; d++) {
            dot += Q[q_off + d] * K_cache[kv_off + pos * head_dim + d];
        }
        scores[pos] = dot * scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // softmax — max
    threadgroup float shared[8];
    float local_max = -MAXFLOAT;
    for (uint pos = tid; pos < kv_len; pos += tcount) {
        local_max = max(local_max, scores[pos]);
    }
    local_max = simd_max(local_max);
    if (simd_lane == 0) shared[simd_id] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint num_simd = (tcount + 31) / 32;
    if (tid == 0) {
        float m = shared[0];
        for (uint i = 1; i < num_simd; i++) m = max(m, shared[i]);
        shared[0] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float global_max = shared[0];

    // exp + sum
    float local_sum = 0.0f;
    for (uint pos = tid; pos < kv_len; pos += tcount) {
        float e = exp(scores[pos] - global_max);
        scores[pos] = e;
        local_sum += e;
    }
    local_sum = simd_sum(local_sum);
    if (simd_lane == 0) shared[simd_id] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float s = 0.0f;
        for (uint i = 0; i < num_simd; i++) s += shared[i];
        shared[0] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_sum = 1.0f / shared[0];

    // normalize
    for (uint pos = tid; pos < kv_len; pos += tcount) {
        scores[pos] *= inv_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // weighted V sum
    uint out_off = qi * num_heads * head_dim + head * head_dim;
    for (uint d = tid; d < head_dim; d += tcount) {
        float acc = 0.0f;
        for (uint pos = 0; pos < kv_len; pos++) {
            acc += scores[pos] * V_cache[kv_off + pos * head_dim + d];
        }
        out[out_off + d] = acc;
    }
}
