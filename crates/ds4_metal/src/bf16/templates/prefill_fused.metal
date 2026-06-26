#include <metal_stdlib>
using namespace metal;

// ── Fused K+V matmul with bias (prefill) ────────────────────────────────────
// Combines two matmul_f16_bias dispatches into one.
// First M*kv_dim threads compute K, next M*kv_dim compute V.
kernel void matmul_f16_kv_bias(
    device const float* A      [[buffer(0)]],   // input (M, K_dim)
    device const bfloat* W_k   [[buffer(1)]],   // K weights (kv_dim, K_dim)
    device const bfloat* W_v   [[buffer(2)]],   // V weights (kv_dim, K_dim)
    device float*       C_k    [[buffer(3)]],   // K output (M, kv_dim)
    device float*       C_v    [[buffer(4)]],   // V output (M, kv_dim)
    device const float* bias_k [[buffer(5)]],   // K bias (kv_dim,)
    device const float* bias_v [[buffer(6)]],   // V bias (kv_dim,)
    constant uint&      M      [[buffer(7)]],   // seq_len
    constant uint&      K_dim  [[buffer(8)]],   // input dim
    constant uint&      kv_dim [[buffer(9)]],   // output dim = nkv * dh
    uint gid [[thread_position_in_grid]])
{
    uint per_proj = M * kv_dim;
    if (gid >= per_proj * 2) return;

    bool is_v = (gid >= per_proj);
    uint local_gid = is_v ? (gid - per_proj) : gid;
    uint row = local_gid / kv_dim;
    uint col = local_gid % kv_dim;

    device const bfloat* W = is_v ? W_v : W_k;
    device const float* bias = is_v ? bias_v : bias_k;

    float sum = 0.0f;
    uint a_base = row * K_dim;
    uint b_base = col * K_dim;
    uint k = 0;
    uint K4 = (K_dim / 4) * 4;
    for (; k < K4; k += 4) {
        sum += A[a_base+k]   * float(W[b_base+k]);
        sum += A[a_base+k+1] * float(W[b_base+k+1]);
        sum += A[a_base+k+2] * float(W[b_base+k+2]);
        sum += A[a_base+k+3] * float(W[b_base+k+3]);
    }
    for (; k < K_dim; k++) sum += A[a_base+k] * float(W[b_base+k]);

    if (is_v) C_v[row * kv_dim + col] = sum + bias[col];
    else      C_k[row * kv_dim + col] = sum + bias[col];
}

// ── Fused Q+K RoPE (prefill) ────────────────────────────────────────────────
// First seq*nh*(dh/2) threads handle Q, next seq*nkv*(dh/2) handle K.
kernel void rope_prefill_qk(
    device float* q           [[buffer(0)]],   // (seq, nh, dh)
    device float* k           [[buffer(1)]],   // (seq, nkv, dh)
    constant uint& seq_len    [[buffer(2)]],
    constant uint& num_heads  [[buffer(3)]],   // Q heads
    constant uint& num_kv_heads [[buffer(4)]], // K heads
    constant uint& head_dim   [[buffer(5)]],
    constant uint& start_pos  [[buffer(6)]],
    constant float& theta     [[buffer(7)]],
    uint gid [[thread_position_in_grid]])
{
    uint half_dim = head_dim / 2;
    uint q_total = seq_len * num_heads * half_dim;
    uint k_total = seq_len * num_kv_heads * half_dim;
    if (gid >= q_total + k_total) return;

    bool is_k = (gid >= q_total);
    uint local_gid = is_k ? (gid - q_total) : gid;
    uint nh = is_k ? num_kv_heads : num_heads;
    device float* x = is_k ? k : q;

    uint si = local_gid / (nh * half_dim);
    uint rem = local_gid % (nh * half_dim);
    uint head = rem / half_dim;
    uint i = rem % half_dim;

    uint pos = start_pos + si;
    float freq = 1.0f / pow(theta, 2.0f * float(i) / float(head_dim));
    float angle = float(pos) * freq;
    float cos_a = cos(angle);
    float sin_a = sin(angle);

    uint base = si * nh * head_dim + head * head_dim + 2 * i;
    float x0 = x[base];
    float x1 = x[base + 1];
    x[base]     = x0 * cos_a - x1 * sin_a;
    x[base + 1] = x0 * sin_a + x1 * cos_a;
}

// ── Fused K+V cache update (prefill) ────────────────────────────────────────
// First seq*nkv*dh threads copy K, next seq*nkv*dh copy V.
kernel void kv_cache_update_prefill_kv(
    device const float* k_src  [[buffer(0)]],   // (seq, nkv, dh)
    device const float* v_src  [[buffer(1)]],   // (seq, nkv, dh)
    device float* k_cache      [[buffer(2)]],   // (nkv, max_seq, dh)
    device float* v_cache      [[buffer(3)]],   // (nkv, max_seq, dh)
    constant uint& num_heads   [[buffer(4)]],
    constant uint& max_seq     [[buffer(5)]],
    constant uint& head_dim    [[buffer(6)]],
    constant uint& start_pos   [[buffer(7)]],
    constant uint& seq_len     [[buffer(8)]],
    uint gid [[thread_position_in_grid]])
{
    uint per_cache = seq_len * num_heads * head_dim;
    if (gid >= per_cache * 2) return;

    bool is_v = (gid >= per_cache);
    uint local_gid = is_v ? (gid - per_cache) : gid;

    uint si = local_gid / (num_heads * head_dim);
    uint rem = local_gid % (num_heads * head_dim);
    uint head = rem / head_dim;
    uint d = rem % head_dim;

    uint src_idx = si * num_heads * head_dim + head * head_dim + d;
    uint dst_idx = head * max_seq * head_dim + (start_pos + si) * head_dim + d;

    if (is_v) v_cache[dst_idx] = v_src[src_idx];
    else      k_cache[dst_idx] = k_src[src_idx];
}

// ── Fused matmul_f16 + residual add (prefill) ──────────────────────────────
// C[i,j] = sum_k A[i*K+k] * float(B[j*K+k]) + R[i*N+j]
kernel void matmul_f16_add(
    device const float* A [[buffer(0)]],   // activation (M, K)
    device const bfloat* B [[buffer(1)]],  // weight (N, K), transposed layout
    device float*       C [[buffer(2)]],   // output (M, N)
    device const float* R [[buffer(3)]],   // residual (M, N)
    constant uint&      M [[buffer(4)]],
    constant uint&      K [[buffer(5)]],
    constant uint&      N [[buffer(6)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= M * N) return;
    uint row = gid / N;
    uint col = gid % N;

    float sum = 0.0f;
    uint a_base = row * K;
    uint b_base = col * K;
    uint k = 0;
    uint K4 = (K / 4) * 4;
    for (; k < K4; k += 4) {
        sum += A[a_base+k]   * float(B[b_base+k]);
        sum += A[a_base+k+1] * float(B[b_base+k+1]);
        sum += A[a_base+k+2] * float(B[b_base+k+2]);
        sum += A[a_base+k+3] * float(B[b_base+k+3]);
    }
    for (; k < K; k++) sum += A[a_base+k] * float(B[b_base+k]);

    C[row * N + col] = sum + R[row * N + col];
}

// ── Fused gate+up matmul + silu_mul (prefill) ──────────────────────────────
// For each output element (i, j):
//   gate = sum_k norm[i,k] * W_gate[j,k]
//   up   = sum_k norm[i,k] * W_up[j,k]
//   out[i,j] = silu(gate) * up
// One thread per output element of the fused result.
kernel void matmul_f16_gate_up_silu(
    device const float* A      [[buffer(0)]],   // norm (M, K)
    device const bfloat* W_gate [[buffer(1)]],  // gate weights (N, K)
    device const bfloat* W_up   [[buffer(2)]],  // up weights (N, K)
    device float*       C      [[buffer(3)]],   // output (M, N)
    constant uint&      M      [[buffer(4)]],
    constant uint&      K      [[buffer(5)]],
    constant uint&      N      [[buffer(6)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= M * N) return;
    uint row = gid / N;
    uint col = gid % N;

    float sum_gate = 0.0f;
    float sum_up = 0.0f;
    uint a_base = row * K;
    uint b_base = col * K;
    uint k = 0;
    uint K4 = (K / 4) * 4;
    for (; k < K4; k += 4) {
        float a0 = A[a_base+k], a1 = A[a_base+k+1], a2 = A[a_base+k+2], a3 = A[a_base+k+3];
        sum_gate += a0 * float(W_gate[b_base+k]) + a1 * float(W_gate[b_base+k+1])
                  + a2 * float(W_gate[b_base+k+2]) + a3 * float(W_gate[b_base+k+3]);
        sum_up   += a0 * float(W_up[b_base+k]) + a1 * float(W_up[b_base+k+1])
                  + a2 * float(W_up[b_base+k+2]) + a3 * float(W_up[b_base+k+3]);
    }
    for (; k < K; k++) {
        float a = A[a_base+k];
        sum_gate += a * float(W_gate[b_base+k]);
        sum_up   += a * float(W_up[b_base+k]);
    }

    // silu(gate) * up
    C[row * N + col] = (sum_gate / (1.0f + exp(-sum_gate))) * sum_up;
}
