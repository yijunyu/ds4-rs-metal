//! The Metal Shading Language kernels the Inkling-2 probe and the served
//! session share. Extracted verbatim from `bin/inkling2_probe.rs` (round 19) so
//! the server can compile the same library the probe verified.

pub const MATVEC_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

static inline float f16_to_f32(ushort bits) {
    uint sign = (bits >> 15) & 1u;
    uint exp = (bits >> 10) & 0x1fu;
    uint mant = bits & 0x3ffu;
    uint f32bits;
    if (exp == 0u) {
        if (mant == 0u) {
            f32bits = sign << 31;
        } else {
            uint e = 0u;
            uint m = mant;
            while ((m & 0x400u) == 0u) {
                m <<= 1;
                e += 1u;
            }
            f32bits = (sign << 31) | ((113u - e) << 23) | ((m & 0x3ffu) << 13);
        }
    } else if (exp == 31u) {
        f32bits = (sign << 31) | (255u << 23) | (mant << 13);
    } else {
        f32bits = (sign << 31) | ((exp - 15u + 127u) << 23) | (mant << 13);
    }
    return as_type<float>(f32bits);
}

kernel void expert_matvec_iq2xxs(device const uchar* w [[buffer(0)]],
                                 constant float* x [[buffer(1)]],
                                 constant ulong* grid [[buffer(2)]],
                                 constant uchar* ksigns [[buffer(3)]],
                                 device float* out [[buffer(4)]],
                                 constant uint& rows [[buffer(5)]],
                                 constant uint& blocks_per_row [[buffer(6)]],
                                 uint gid [[thread_position_in_grid]]) {
    if (gid >= rows) {
        return;
    }
    device const uchar* rw = w + (ulong)gid * (ulong)blocks_per_row * 66ul;
    float acc = 0.0f;
    for (uint b = 0; b < blocks_per_row; ++b) {
        device const uchar* blk = rw + (ulong)b * 66ul;
        ushort h = (ushort)blk[0] | ((ushort)blk[1] << 8);
        float d = f16_to_f32(h);
        for (uint ib32 = 0; ib32 < 8; ++ib32) {
            uint base = 2u + 8u * ib32;
            uint aux_g = (uint)blk[base] | ((uint)blk[base + 1] << 8) | ((uint)blk[base + 2] << 16) | ((uint)blk[base + 3] << 24);
            uint aux_s = (uint)blk[base + 4] | ((uint)blk[base + 5] << 8) | ((uint)blk[base + 6] << 16) | ((uint)blk[base + 7] << 24);
            float dl = d * (0.5f + float(aux_s >> 28)) * 0.25f;
            for (uint k = 0; k < 4; ++k) {
                uint idx = (aux_g >> (8u * k)) & 255u;
                ulong g = grid[idx];
                uchar signs = ksigns[(aux_s >> (7u * k)) & 127u];
                uint vbase = b * 256u + ib32 * 32u + k * 8u;
                for (uint ii = 0; ii < 8; ++ii) {
                    uchar gb = (uchar)((g >> (8u * ii)) & 255u);
                    float s = (signs & (1u << ii)) ? -1.0f : 1.0f;
                    acc += dl * float((int8_t)gb) * s * x[vbase + ii];
                }
            }
        }
    }
    out[gid] = acc;
}

// Round 42: the single-thread-per-row matvec starves the GPU. The gate_up
// dispatch is 4,608 threads (18 threadgroups of 256) each streaming an 18-block
// row serially, which measured 3.3 GB/s of effective weight throughput on
// resident bytes. These variants split a row across eight adjacent lanes: the
// block loop is strided by the segment, and the eight partial sums are folded
// with a simdgroup tree (deltas 1, 2, 4 - aligned inside a 32-lane group, so no
// shuffle crosses a simdgroup). Same arithmetic, same order within a block, so
// the result differs only by the reduction order.
kernel void expert_matvec_iq2xxs_s8(device const uchar* w [[buffer(0)]],
                                    constant float* x [[buffer(1)]],
                                    constant ulong* grid [[buffer(2)]],
                                    constant uchar* ksigns [[buffer(3)]],
                                    device float* out [[buffer(4)]],
                                    constant uint& rows [[buffer(5)]],
                                    constant uint& blocks_per_row [[buffer(6)]],
                                    uint gid [[thread_position_in_grid]]) {
    uint row = gid / 8u;
    uint seg = gid % 8u;
    if (row >= rows) {
        return;
    }
    device const uchar* rw = w + (ulong)row * (ulong)blocks_per_row * 66ul;
    float acc = 0.0f;
    for (uint b = seg; b < blocks_per_row; b += 8u) {
        device const uchar* blk = rw + (ulong)b * 66ul;
        ushort h = (ushort)blk[0] | ((ushort)blk[1] << 8);
        float d = f16_to_f32(h);
        for (uint ib32 = 0; ib32 < 8; ++ib32) {
            uint base = 2u + 8u * ib32;
            uint aux_g = (uint)blk[base] | ((uint)blk[base + 1] << 8) | ((uint)blk[base + 2] << 16) | ((uint)blk[base + 3] << 24);
            uint aux_s = (uint)blk[base + 4] | ((uint)blk[base + 5] << 8) | ((uint)blk[base + 6] << 16) | ((uint)blk[base + 7] << 24);
            float dl = d * (0.5f + float(aux_s >> 28)) * 0.25f;
            for (uint k = 0; k < 4; ++k) {
                uint idx = (aux_g >> (8u * k)) & 255u;
                ulong g = grid[idx];
                uchar signs = ksigns[(aux_s >> (7u * k)) & 127u];
                uint vbase = b * 256u + ib32 * 32u + k * 8u;
                for (uint ii = 0; ii < 8; ++ii) {
                    uchar gb = (uchar)((g >> (8u * ii)) & 255u);
                    float s = (signs & (1u << ii)) ? -1.0f : 1.0f;
                    acc += dl * float((int8_t)gb) * s * x[vbase + ii];
                }
            }
        }
    }
    acc += simd_shuffle_down(acc, 1);
    acc += simd_shuffle_down(acc, 2);
    acc += simd_shuffle_down(acc, 4);
    if (seg == 0u) {
        out[row] = acc;
    }
}

kernel void expert_matvec_iq3xxs_s8(device const uchar* w [[buffer(0)]],
                                    constant float* x [[buffer(1)]],
                                    constant uint* grid [[buffer(2)]],
                                    constant uchar* ksigns [[buffer(3)]],
                                    device float* out [[buffer(4)]],
                                    constant uint& rows [[buffer(5)]],
                                    constant uint& blocks_per_row [[buffer(6)]],
                                    uint gid [[thread_position_in_grid]]) {
    uint row = gid / 8u;
    uint seg = gid % 8u;
    if (row >= rows) {
        return;
    }
    device const uchar* rw = w + (ulong)row * (ulong)blocks_per_row * 98ul;
    float acc = 0.0f;
    for (uint b = seg; b < blocks_per_row; b += 8u) {
        device const uchar* blk = rw + (ulong)b * 98ul;
        ushort h = (ushort)blk[0] | ((ushort)blk[1] << 8);
        float d = f16_to_f32(h);
        for (uint ib32 = 0; ib32 < 8; ++ib32) {
            uint sa = 66u + 4u * ib32;
            uint aux = (uint)blk[sa] | ((uint)blk[sa + 1] << 8) | ((uint)blk[sa + 2] << 16) | ((uint)blk[sa + 3] << 24);
            float db = d * (0.5f + float(aux >> 28)) * 0.5f;
            for (uint l = 0; l < 4; ++l) {
                uchar signs = ksigns[(aux >> (7u * l)) & 127u];
                uint qbase = 2u + 8u * ib32 + 2u * l;
                uint g1 = grid[(uint)blk[qbase]];
                uint g2 = grid[(uint)blk[qbase + 1]];
                uint vb = b * 256u + ib32 * 32u + l * 8u;
                for (uint j = 0; j < 4; ++j) {
                    float s1 = (signs & (1u << j)) ? -1.0f : 1.0f;
                    float s2 = (signs & (1u << (j + 4u))) ? -1.0f : 1.0f;
                    float v1 = db * float((uchar)((g1 >> (8u * j)) & 255u)) * s1;
                    float v2 = db * float((uchar)((g2 >> (8u * j)) & 255u)) * s2;
                    acc += v1 * x[vb + j];
                    acc += v2 * x[vb + 4u + j];
                }
            }
        }
    }
    acc += simd_shuffle_down(acc, 1);
    acc += simd_shuffle_down(acc, 2);
    acc += simd_shuffle_down(acc, 4);
    if (seg == 0u) {
        out[row] = acc;
    }
}

kernel void situ_pair(device const float* g [[buffer(0)]],
                      device float* h [[buffer(1)]],
                      constant float& beta [[buffer(2)]],
                      constant float& lb [[buffer(3)]],
                      constant uint& dexp [[buffer(4)]],
                      uint gid [[thread_position_in_grid]]) {
    if (gid >= dexp) {
        return;
    }
    float gate = g[gid];
    float up = g[dexp + gid];
    float sig = 1.0f / (1.0f + exp(-gate));
    float act = beta * tanh(gate / beta) * sig;
    float uu = (lb > 0.0f) ? (lb * tanh(up / lb)) : up;
    h[gid] = act * uu;
}

kernel void expert_matvec_iq3xxs(device const uchar* w [[buffer(0)]],
                                 constant float* x [[buffer(1)]],
                                 constant uint* grid [[buffer(2)]],
                                 constant uchar* ksigns [[buffer(3)]],
                                 device float* out [[buffer(4)]],
                                 constant uint& rows [[buffer(5)]],
                                 constant uint& blocks_per_row [[buffer(6)]],
                                 uint gid [[thread_position_in_grid]]) {
    if (gid >= rows) {
        return;
    }
    device const uchar* rw = w + (ulong)gid * (ulong)blocks_per_row * 98ul;
    float acc = 0.0f;
    for (uint b = 0; b < blocks_per_row; ++b) {
        device const uchar* blk = rw + (ulong)b * 98ul;
        ushort h = (ushort)blk[0] | ((ushort)blk[1] << 8);
        float d = f16_to_f32(h);
        for (uint ib32 = 0; ib32 < 8; ++ib32) {
            uint sa = 66u + 4u * ib32;
            uint aux = (uint)blk[sa] | ((uint)blk[sa + 1] << 8) | ((uint)blk[sa + 2] << 16) | ((uint)blk[sa + 3] << 24);
            float db = d * (0.5f + float(aux >> 28)) * 0.5f;
            for (uint l = 0; l < 4; ++l) {
                uchar signs = ksigns[(aux >> (7u * l)) & 127u];
                uint qbase = 2u + 8u * ib32 + 2u * l;
                uint g1 = grid[(uint)blk[qbase]];
                uint g2 = grid[(uint)blk[qbase + 1]];
                uint vb = b * 256u + ib32 * 32u + l * 8u;
                for (uint j = 0; j < 4; ++j) {
                    float s1 = (signs & (1u << j)) ? -1.0f : 1.0f;
                    float s2 = (signs & (1u << (j + 4u))) ? -1.0f : 1.0f;
                    float v1 = db * float((uchar)((g1 >> (8u * j)) & 255u)) * s1;
                    float v2 = db * float((uchar)((g2 >> (8u * j)) & 255u)) * s2;
                    acc += v1 * x[vb + j];
                    acc += v2 * x[vb + 4u + j];
                }
            }
        }
    }
    out[gid] = acc;
}

kernel void router_matvec_f32(device const float* w [[buffer(0)]],
                              constant float* x [[buffer(1)]],
                              device float* out [[buffer(2)]],
                              constant uint& rows [[buffer(3)]],
                              constant uint& cols [[buffer(4)]],
                              uint gid [[thread_position_in_grid]]) {
    if (gid >= rows) {
        return;
    }
    device const float* row = w + (ulong)gid * (ulong)cols;
    float acc = 0.0f;
    for (uint i = 0; i < cols; ++i) {
        acc += row[i] * x[i];
    }
    out[gid] = acc;
}

kernel void expert_matvec_iq2s(device const uchar* w [[buffer(0)]],
                               constant float* x [[buffer(1)]],
                               constant ulong* grid [[buffer(2)]],
                               device float* out [[buffer(3)]],
                               constant uint& rows [[buffer(4)]],
                               constant uint& blocks_per_row [[buffer(5)]],
                               uint gid [[thread_position_in_grid]]) {
    if (gid >= rows) {
        return;
    }
    device const uchar* rw = w + (ulong)gid * (ulong)blocks_per_row * 82ul;
    float acc = 0.0f;
    for (uint b = 0; b < blocks_per_row; ++b) {
        device const uchar* blk = rw + (ulong)b * 82ul;
        ushort h = (ushort)blk[0] | ((ushort)blk[1] << 8);
        float d = f16_to_f32(h);
        for (uint ib32 = 0; ib32 < 8; ++ib32) {
            uchar sc = blk[74u + ib32];
            float db0 = d * (0.5f + float(sc & 0x0fu)) * 0.25f;
            float db1 = d * (0.5f + float(sc >> 4)) * 0.25f;
            uchar qhb = blk[66u + ib32];
            for (uint l = 0; l < 4; ++l) {
                uint idx = (uint)blk[2u + 4u * ib32 + l] | ((((uint)qhb << (8u - 2u * l)) & 0x300u));
                ulong g = grid[idx];
                uchar signs = blk[34u + 4u * ib32 + l];
                float db = (l < 2u) ? db0 : db1;
                uint vb = b * 256u + ib32 * 32u + l * 8u;
                for (uint j = 0; j < 8; ++j) {
                    float s = (signs & (1u << j)) ? -1.0f : 1.0f;
                    float gv = float((uchar)((g >> (8u * j)) & 255u));
                    acc += db * gv * s * x[vb + j];
                }
            }
        }
    }
    out[gid] = acc;
}

kernel void expert_matvec_iq4xs(device const uchar* w [[buffer(0)]],
                                constant float* x [[buffer(1)]],
                                constant float* kv [[buffer(2)]],
                                device float* out [[buffer(3)]],
                                constant uint& rows [[buffer(4)]],
                                constant uint& blocks_per_row [[buffer(5)]],
                                uint gid [[thread_position_in_grid]]) {
    if (gid >= rows) {
        return;
    }
    device const uchar* rw = w + (ulong)gid * (ulong)blocks_per_row * 136ul;
    float acc = 0.0f;
    for (uint b = 0; b < blocks_per_row; ++b) {
        device const uchar* blk = rw + (ulong)b * 136ul;
        ushort h = (ushort)blk[0] | ((ushort)blk[1] << 8);
        float d = f16_to_f32(h);
        ushort sh = (ushort)blk[2] | ((ushort)blk[3] << 8);
        for (uint ib = 0; ib < 8; ++ib) {
            uint sl = blk[4u + ib / 2u];
            uint ls = (uint)((sl >> (4u * (ib % 2u))) & 0x0fu) | ((((uint)sh >> (2u * ib)) & 3u) << 4);
            float dl = d * float((int)ls - 32);
            uint qbase = 8u + ib * 16u;
            uint vb = b * 256u + ib * 32u;
            for (uint j = 0; j < 16; ++j) {
                uchar q = blk[qbase + j];
                float v_lo = dl * kv[q & 0x0fu];
                float v_hi = dl * kv[q >> 4];
                acc += v_lo * x[vb + j];
                acc += v_hi * x[vb + 16u + j];
            }
        }
    }
    out[gid] = acc;
}


// Batched variants: one dispatch for K tokens that share an expert. gid decodes
// to (token, row); the weight rows are the same for all tokens.
kernel void expert_matvec_iq2xxs_t(device const uchar* w [[buffer(0)]],
                                   device const float* x [[buffer(1)]],
                                   constant ulong* grid [[buffer(2)]],
                                   constant uchar* ksigns [[buffer(3)]],
                                   device float* out [[buffer(4)]],
                                   constant uint& rows [[buffer(5)]],
                                   constant uint& blocks_per_row [[buffer(6)]],
                                   constant uint& ntok [[buffer(7)]],
                                   uint gid [[thread_position_in_grid]]) {
    uint t = gid / rows;
    uint g = gid % rows;
    if (t >= ntok) {
        return;
    }
    uint d = blocks_per_row * 256u;
    device const float* xt = x + (ulong)t * d;
    device const uchar* rw = w + (ulong)g * (ulong)blocks_per_row * 66ul;
    float acc = 0.0f;
    for (uint b = 0; b < blocks_per_row; ++b) {
        device const uchar* blk = rw + (ulong)b * 66ul;
        ushort h = (ushort)blk[0] | ((ushort)blk[1] << 8);
        float dd = f16_to_f32(h);
        for (uint ib32 = 0; ib32 < 8; ++ib32) {
            uint base = 2u + 8u * ib32;
            uint aux_g = (uint)blk[base] | ((uint)blk[base + 1] << 8) | ((uint)blk[base + 2] << 16) | ((uint)blk[base + 3] << 24);
            uint aux_s = (uint)blk[base + 4] | ((uint)blk[base + 5] << 8) | ((uint)blk[base + 6] << 16) | ((uint)blk[base + 7] << 24);
            float dl = dd * (0.5f + float(aux_s >> 28)) * 0.25f;
            for (uint k = 0; k < 4; ++k) {
                uint idx = (aux_g >> (8u * k)) & 255u;
                ulong gg = grid[idx];
                uchar signs = ksigns[(aux_s >> (7u * k)) & 127u];
                uint vbase = b * 256u + ib32 * 32u + k * 8u;
                for (uint ii = 0; ii < 8; ++ii) {
                    uchar gb = (uchar)((gg >> (8u * ii)) & 255u);
                    float sg = (signs & (1u << ii)) ? -1.0f : 1.0f;
                    acc += dl * float((int8_t)gb) * sg * xt[vbase + ii];
                }
            }
        }
    }
    out[(ulong)t * rows + g] = acc;
}

kernel void expert_matvec_iq2s_t(device const uchar* w [[buffer(0)]],
                                 device const float* x [[buffer(1)]],
                                 constant ulong* grid [[buffer(2)]],
                                 device float* out [[buffer(3)]],
                                 constant uint& rows [[buffer(4)]],
                                 constant uint& blocks_per_row [[buffer(5)]],
                                 constant uint& ntok [[buffer(6)]],
                                 uint gid [[thread_position_in_grid]]) {
    uint t = gid / rows;
    uint g = gid % rows;
    if (t >= ntok) {
        return;
    }
    uint d = blocks_per_row * 256u;
    device const float* xt = x + (ulong)t * d;
    device const uchar* rw = w + (ulong)g * (ulong)blocks_per_row * 82ul;
    float acc = 0.0f;
    for (uint b = 0; b < blocks_per_row; ++b) {
        device const uchar* blk = rw + (ulong)b * 82ul;
        ushort h = (ushort)blk[0] | ((ushort)blk[1] << 8);
        float dd = f16_to_f32(h);
        for (uint ib32 = 0; ib32 < 8; ++ib32) {
            uchar sc = blk[74u + ib32];
            float db0 = dd * (0.5f + float(sc & 0x0fu)) * 0.25f;
            float db1 = dd * (0.5f + float(sc >> 4)) * 0.25f;
            uchar qhb = blk[66u + ib32];
            for (uint l = 0; l < 4; ++l) {
                uint idx = (uint)blk[2u + 4u * ib32 + l] | ((((uint)qhb << (8u - 2u * l)) & 0x300u));
                ulong gg = grid[idx];
                uchar signs = blk[34u + 4u * ib32 + l];
                float db = (l < 2u) ? db0 : db1;
                uint vb = b * 256u + ib32 * 32u + l * 8u;
                for (uint j = 0; j < 8; ++j) {
                    float sg = (signs & (1u << j)) ? -1.0f : 1.0f;
                    float gv = float((uchar)((gg >> (8u * j)) & 255u));
                    acc += db * gv * sg * xt[vb + j];
                }
            }
        }
    }
    out[(ulong)t * rows + g] = acc;
}

kernel void expert_matvec_iq3xxs_t(device const uchar* w [[buffer(0)]],
                                   device const float* x [[buffer(1)]],
                                   constant uint* grid [[buffer(2)]],
                                   constant uchar* ksigns [[buffer(3)]],
                                   device float* out [[buffer(4)]],
                                   constant uint& rows [[buffer(5)]],
                                   constant uint& blocks_per_row [[buffer(6)]],
                                   constant uint& ntok [[buffer(7)]],
                                   uint gid [[thread_position_in_grid]]) {
    uint t = gid / rows;
    uint g = gid % rows;
    if (t >= ntok) {
        return;
    }
    uint d = blocks_per_row * 256u;
    device const float* xt = x + (ulong)t * d;
    device const uchar* rw = w + (ulong)g * (ulong)blocks_per_row * 98ul;
    float acc = 0.0f;
    for (uint b = 0; b < blocks_per_row; ++b) {
        device const uchar* blk = rw + (ulong)b * 98ul;
        ushort h = (ushort)blk[0] | ((ushort)blk[1] << 8);
        float dd = f16_to_f32(h);
        for (uint ib32 = 0; ib32 < 8; ++ib32) {
            uint sa = 66u + 4u * ib32;
            uint aux = (uint)blk[sa] | ((uint)blk[sa + 1] << 8) | ((uint)blk[sa + 2] << 16) | ((uint)blk[sa + 3] << 24);
            float db = dd * (0.5f + float(aux >> 28)) * 0.5f;
            for (uint l = 0; l < 4; ++l) {
                uchar signs = ksigns[(aux >> (7u * l)) & 127u];
                uint qbase = 2u + 8u * ib32 + 2u * l;
                uint g1 = grid[(uint)blk[qbase]];
                uint g2 = grid[(uint)blk[qbase + 1]];
                uint vb = b * 256u + ib32 * 32u + l * 8u;
                for (uint j = 0; j < 4; ++j) {
                    float s1 = (signs & (1u << j)) ? -1.0f : 1.0f;
                    float s2 = (signs & (1u << (j + 4u))) ? -1.0f : 1.0f;
                    float v1 = db * float((uchar)((g1 >> (8u * j)) & 255u)) * s1;
                    float v2 = db * float((uchar)((g2 >> (8u * j)) & 255u)) * s2;
                    acc += v1 * xt[vb + j];
                    acc += v2 * xt[vb + 4u + j];
                }
            }
        }
    }
    out[(ulong)t * rows + g] = acc;
}

kernel void expert_matvec_iq4xs_t(device const uchar* w [[buffer(0)]],
                                  device const float* x [[buffer(1)]],
                                  constant float* kv [[buffer(2)]],
                                  device float* out [[buffer(3)]],
                                  constant uint& rows [[buffer(4)]],
                                  constant uint& blocks_per_row [[buffer(5)]],
                                  constant uint& ntok [[buffer(6)]],
                                  uint gid [[thread_position_in_grid]]) {
    uint t = gid / rows;
    uint g = gid % rows;
    if (t >= ntok) {
        return;
    }
    uint d = blocks_per_row * 256u;
    device const float* xt = x + (ulong)t * d;
    device const uchar* rw = w + (ulong)g * (ulong)blocks_per_row * 136ul;
    float acc = 0.0f;
    for (uint b = 0; b < blocks_per_row; ++b) {
        device const uchar* blk = rw + (ulong)b * 136ul;
        ushort h = (ushort)blk[0] | ((ushort)blk[1] << 8);
        float dd = f16_to_f32(h);
        ushort sh = (ushort)blk[2] | ((ushort)blk[3] << 8);
        for (uint ib = 0; ib < 8; ++ib) {
            uint sl = blk[4u + ib / 2u];
            uint ls = (uint)((sl >> (4u * (ib % 2u))) & 0x0fu) | ((((uint)sh >> (2u * ib)) & 3u) << 4);
            float dl = dd * float((int)ls - 32);
            uint qbase = 8u + ib * 16u;
            uint vb = b * 256u + ib * 32u;
            for (uint j = 0; j < 16; ++j) {
                uchar q = blk[qbase + j];
                float v_lo = dl * kv[q & 0x0fu];
                float v_hi = dl * kv[q >> 4];
                acc += v_lo * xt[vb + j];
                acc += v_hi * xt[vb + 16u + j];
            }
        }
    }
    out[(ulong)t * rows + g] = acc;
}

kernel void situ_pair_t(device const float* g [[buffer(0)]],
                        device float* h [[buffer(1)]],
                        constant float& beta [[buffer(2)]],
                        constant float& lb [[buffer(3)]],
                        constant uint& dexp [[buffer(4)]],
                        constant uint& ntok [[buffer(5)]],
                        uint gid [[thread_position_in_grid]]) {
    uint t = gid / dexp;
    uint i = gid % dexp;
    if (t >= ntok) {
        return;
    }
    device const float* gt = g + (ulong)t * 2u * dexp;
    device float* ht = h + (ulong)t * dexp;
    float gate = gt[i];
    float up = gt[dexp + i];
    float sig = 1.0f / (1.0f + exp(-gate));
    float act = beta * tanh(gate / beta) * sig;
    float uu = (lb > 0.0f) ? (lb * tanh(up / lb)) : up;
    ht[i] = act * uu;
}

kernel void dense_matvec_q6k(device const uchar* w [[buffer(0)]],
                             constant float* x [[buffer(1)]],
                             device float* out [[buffer(2)]],
                             constant uint& rows [[buffer(3)]],
                             constant uint& blocks_per_row [[buffer(4)]],
                             uint gid [[thread_position_in_grid]]) {
    if (gid >= rows) {
        return;
    }
    device const uchar* rw = w + (ulong)gid * (ulong)blocks_per_row * 210ul;
    float acc = 0.0f;
    for (uint b = 0; b < blocks_per_row; ++b) {
        device const uchar* blk = rw + (ulong)b * 210ul;
        ushort h = (ushort)blk[208] | ((ushort)blk[209] << 8);
        float d = f16_to_f32(h);
        uint vb = b * 256u;
        for (uint hf = 0; hf < 2u; ++hf) {
            for (uint group = 0; group < 4u; ++group) {
                for (uint l = 0; l < 32u; ++l) {
                    uint ql = hf * 64u + l + ((group == 1u || group == 3u) ? 32u : 0u);
                    uchar qlb = blk[ql];
                    uint nib = (group >= 2u) ? (uint)(qlb >> 4) : (uint)(qlb & 0x0fu);
                    uint qhb = blk[128u + hf * 32u + l];
                    uint bits = (qhb >> (2u * group)) & 3u;
                    int q = (int)(nib | (bits << 4)) - 32;
                    uint is = 8u * hf + (l >> 4) + 2u * group;
                    float sc = (float)(int8_t)blk[192u + is];
                    uint vi = vb + hf * 128u + group * 32u + l;
                    acc += d * sc * (float)q * x[vi];
                }
            }
        }
    }
    out[gid] = acc;
}

kernel void dense_matvec_q8_0(device const uchar* w [[buffer(0)]],
                              constant float* x [[buffer(1)]],
                              device float* out [[buffer(2)]],
                              constant uint& rows [[buffer(3)]],
                              constant uint& blocks_per_row [[buffer(4)]],
                              uint gid [[thread_position_in_grid]]) {
    if (gid >= rows) {
        return;
    }
    device const uchar* rw = w + (ulong)gid * (ulong)blocks_per_row * 34ul;
    float acc = 0.0f;
    for (uint b = 0; b < blocks_per_row; ++b) {
        device const uchar* blk = rw + (ulong)b * 34ul;
        ushort h = (ushort)blk[0] | ((ushort)blk[1] << 8);
        float d = f16_to_f32(h);
        uint vb = b * 32u;
        for (uint k = 0; k < 32u; ++k) {
            acc += d * (float)(int8_t)blk[2u + k] * x[vb + k];
        }
    }
    out[gid] = acc;
}

// Round 46: eight-way row split for the dense matvecs. Same arithmetic and the
// same per-block order as router_matvec_f32, with one row's work spread over
// eight lanes of the same simdgroup and a 1/2/4 shuffle fold; lane 0 writes the
// row. The ffn router is 384 rows, so the one-thread-per-row kernel was two
// threadgroups on a 64-core GPU.
kernel void router_matvec_f32_x8(device const float* w [[buffer(0)]],
                                 constant float* x [[buffer(1)]],
                                 device float* out [[buffer(2)]],
                                 constant uint& rows [[buffer(3)]],
                                 constant uint& cols [[buffer(4)]],
                                 uint gid [[thread_position_in_grid]]) {
    uint row = gid / 8u;
    uint seg = gid % 8u;
    if (row >= rows) {
        return;
    }
    device const float* rw = w + (ulong)row * (ulong)cols;
    float acc = 0.0f;
    for (uint i = seg; i < cols; i += 8u) {
        acc += rw[i] * x[i];
    }
    acc += simd_shuffle_down(acc, 1);
    acc += simd_shuffle_down(acc, 2);
    acc += simd_shuffle_down(acc, 4);
    if (seg == 0u) {
        out[row] = acc;
    }
}

kernel void dense_matvec_q6k_x8(device const uchar* w [[buffer(0)]],
                                constant float* x [[buffer(1)]],
                                device float* out [[buffer(2)]],
                                constant uint& rows [[buffer(3)]],
                                constant uint& blocks_per_row [[buffer(4)]],
                                uint gid [[thread_position_in_grid]]) {
    uint row = gid / 8u;
    uint seg = gid % 8u;
    if (row >= rows) {
        return;
    }
    device const uchar* rw = w + (ulong)row * (ulong)blocks_per_row * 210ul;
    float acc = 0.0f;
    for (uint b = seg; b < blocks_per_row; b += 8u) {
        device const uchar* blk = rw + (ulong)b * 210ul;
        ushort h = (ushort)blk[208] | ((ushort)blk[209] << 8);
        float d = f16_to_f32(h);
        uint vb = b * 256u;
        for (uint hf = 0; hf < 2u; ++hf) {
            for (uint group = 0; group < 4u; ++group) {
                for (uint l = 0; l < 32u; ++l) {
                    uint ql = hf * 64u + l + ((group == 1u || group == 3u) ? 32u : 0u);
                    uchar qlb = blk[ql];
                    uint nib = (group >= 2u) ? (uint)(qlb >> 4) : (uint)(qlb & 0x0fu);
                    uint qhb = blk[128u + hf * 32u + l];
                    uint bits = (qhb >> (2u * group)) & 3u;
                    int q = (int)(nib | (bits << 4)) - 32;
                    uint is = 8u * hf + (l >> 4) + 2u * group;
                    float sc = (float)(int8_t)blk[192u + is];
                    uint vi = vb + hf * 128u + group * 32u + l;
                    acc += d * sc * (float)q * x[vi];
                }
            }
        }
    }
    acc += simd_shuffle_down(acc, 1);
    acc += simd_shuffle_down(acc, 2);
    acc += simd_shuffle_down(acc, 4);
    if (seg == 0u) {
        out[row] = acc;
    }
}

kernel void dense_matvec_q8_0_x8(device const uchar* w [[buffer(0)]],
                                 constant float* x [[buffer(1)]],
                                 device float* out [[buffer(2)]],
                                 constant uint& rows [[buffer(3)]],
                                 constant uint& blocks_per_row [[buffer(4)]],
                                 uint gid [[thread_position_in_grid]]) {
    uint row = gid / 8u;
    uint seg = gid % 8u;
    if (row >= rows) {
        return;
    }
    device const uchar* rw = w + (ulong)row * (ulong)blocks_per_row * 34ul;
    float acc = 0.0f;
    for (uint b = seg; b < blocks_per_row; b += 8u) {
        device const uchar* blk = rw + (ulong)b * 34ul;
        ushort h = (ushort)blk[0] | ((ushort)blk[1] << 8);
        float d = f16_to_f32(h);
        uint vb = b * 32u;
        for (uint k = 0; k < 32u; ++k) {
            acc += d * (float)(int8_t)blk[2u + k] * x[vb + k];
        }
    }
    acc += simd_shuffle_down(acc, 1);
    acc += simd_shuffle_down(acc, 2);
    acc += simd_shuffle_down(acc, 4);
    if (seg == 0u) {
        out[row] = acc;
    }
}

kernel void dequant_q8_0(device const uchar* w [[buffer(0)]],
                         device float* out [[buffer(1)]],
                         constant uint& n_blocks [[buffer(2)]],
                         uint gid [[thread_position_in_grid]]) {
    uint blk = gid >> 5;
    if (blk >= n_blocks) {
        return;
    }
    uint k = gid & 31u;
    device const uchar* b = w + (ulong)blk * 34ul;
    ushort h = (ushort)b[0] | ((ushort)b[1] << 8);
    float d = f16_to_f32(h);
    out[gid] = d * (float)(int8_t)b[2u + k];
}

kernel void dequant_q4k(device const uchar* w [[buffer(0)]],
                        device float* out [[buffer(1)]],
                        constant uint& n_blocks [[buffer(2)]],
                        uint gid [[thread_position_in_grid]]) {
    uint blk = gid >> 8;
    if (blk >= n_blocks) {
        return;
    }
    uint vi = gid & 255u;
    uint i_sb = vi >> 5;
    uint k = vi & 31u;
    device const uchar* b = w + (ulong)blk * 144ul;
    ushort dh = (ushort)b[0] | ((ushort)b[1] << 8);
    ushort mh = (ushort)b[2] | ((ushort)b[3] << 8);
    float d = f16_to_f32(dh);
    float dmin = f16_to_f32(mh);
    uint sc;
    uint mn;
    if (i_sb < 4u) {
        sc = (uint)b[4u + i_sb] & 63u;
        mn = (uint)b[8u + i_sb] & 63u;
    } else {
        sc = ((uint)b[8u + i_sb] & 0x0fu) | (((uint)b[i_sb] >> 6) << 4);
        mn = ((uint)b[8u + i_sb] >> 4) | (((uint)b[4u + i_sb] >> 6) << 4);
    }
    uchar q = b[16u + (i_sb / 2u) * 32u + k];
    uint nib = (i_sb & 1u) ? (uint)(q >> 4) : (uint)(q & 0x0fu);
    out[gid] = d * (float)sc * (float)nib - dmin * (float)mn;
}

kernel void conv_taps(device const float* x [[buffer(0)]],
                      constant float* w [[buffer(1)]],
                      device float* out [[buffer(2)]],
                      constant uint& n_tok [[buffer(3)]],
                      constant uint& channels [[buffer(4)]],
                      constant uint& k [[buffer(5)]],
                      constant float& scale [[buffer(6)]],
                      uint gid [[thread_position_in_grid]]) {
    uint t = gid / channels;
    uint c = gid % channels;
    if (t >= n_tok) {
        return;
    }
    float acc = 0.0f;
    for (uint j = 0; j < k; ++j) {
        int src = (int)t + (int)j - (int)(k - 1u);
        if (src >= 0) {
            acc += w[c * k + j] * x[(uint)src * channels + c];
        }
    }
    out[gid] = (x[gid] + acc) * scale;
}

kernel void conv_taps_dynamic(device const float* x [[buffer(0)]],
                              constant float* w [[buffer(1)]],
                              constant float* dyn [[buffer(2)]],
                              device float* out [[buffer(3)]],
                              constant uint& n_tok [[buffer(4)]],
                              constant uint& channels [[buffer(5)]],
                              constant uint& k [[buffer(6)]],
                              constant uint& n_kv [[buffer(7)]],
                              constant uint& hd [[buffer(8)]],
                              constant float& scale [[buffer(9)]],
                              uint gid [[thread_position_in_grid]]) {
    uint t = gid / channels;
    uint c = gid % channels;
    if (t >= n_tok) {
        return;
    }
    float acc = 0.0f;
    for (uint j = 0; j < k; ++j) {
        int src = (int)t + (int)j - (int)(k - 1u);
        if (src >= 0) {
            acc += w[c * k + j] * x[(uint)src * channels + c];
        }
    }
    uint h = c / hd;
    for (uint lag = 0; lag < k; ++lag) {
        int src = (int)t - (int)lag;
        if (src >= 0) {
            float tap = dyn[t * k * n_kv + lag + k * h];
            acc += tap * x[(uint)src * channels + c];
        }
    }
    out[gid] = (x[gid] + acc) * scale;
}

kernel void scale_clip_rows(device const float* x [[buffer(0)]],
                            constant float* scale [[buffer(1)]],
                            device float* out [[buffer(2)]],
                            constant uint& n_tok [[buffer(3)]],
                            constant uint& rows [[buffer(4)]],
                            constant uint& rowlen [[buffer(5)]],
                            constant float& threshold [[buffer(6)]],
                            uint gid [[thread_position_in_grid]]) {
    uint t = gid / rows;
    uint r = gid % rows;
    if (t >= n_tok) {
        return;
    }
    uint base = (t * rows + r) * rowlen;
    float ss = 0.0f;
    for (uint c = 0; c < rowlen; ++c) {
        float v = x[base + c] * scale[r * rowlen + c];
        out[base + c] = v;
        ss += v * v;
    }
    float norm = sqrt(ss) + 1e-6f;
    float factor = clamp(threshold / norm, 0.0f, 1.0f);
    for (uint c = 0; c < rowlen; ++c) {
        out[base + c] *= factor;
    }
}

kernel void vnorm_heads(device const float* x [[buffer(0)]],
                        device float* out [[buffer(1)]],
                        constant uint& n_tok [[buffer(2)]],
                        constant uint& n_head [[buffer(3)]],
                        constant uint& hd [[buffer(4)]],
                        constant float& eps [[buffer(5)]],
                        uint gid [[thread_position_in_grid]]) {
    uint t = gid / n_head;
    uint h = gid % n_head;
    if (t >= n_tok) {
        return;
    }
    uint base = (t * n_head + h) * hd;
    float ss = 0.0f;
    for (uint c = 0; c < hd; ++c) {
        float v = x[base + c];
        ss += v * v;
    }
    float inv = 1.0f / sqrt(ss / (float)hd + eps);
    for (uint c = 0; c < hd; ++c) {
        out[base + c] = x[base + c] * inv;
    }
}

// Residual mix: RMS-normalise each carried state (eps 1e-6), score it with
// the query (dot/sqrt(d)), softmax over states. One thread per query; the
// normalisation inverses are shared with mix_apply.
kernel void mix_weights(device const float* states [[buffer(0)]],
                        device const float* query [[buffer(1)]],
                        device float* weights [[buffer(2)]],
                        device float* invs [[buffer(3)]],
                        constant uint& n_states [[buffer(4)]],
                        constant uint& nq [[buffer(5)]],
                        constant uint& d [[buffer(6)]],
                        constant float& eps [[buffer(7)]],
                        constant float& scale [[buffer(8)]],
                        uint tgid [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_threadgroup]],
                        uint tg_size [[threads_per_threadgroup]]) {
    threadgroup float red[256];
    threadgroup float sc[16];
    if (tgid >= nq || n_states > 16u) {
        return;
    }
    device const float* qv = query + (ulong)tgid * d;
    for (uint s = 0; s < n_states; ++s) {
        device const float* st = states + (ulong)s * d;
        float ss = 0.0f;
        for (uint c = lane; c < d; c += tg_size) {
            float v = st[c];
            ss += v * v;
        }
        red[lane] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint off = tg_size / 2u; off > 0u; off >>= 1) {
            if (lane < off) {
                red[lane] += red[lane + off];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float inv = 1.0f / sqrt(red[0] / (float)d + eps);
        if (lane == 0u) {
            invs[s] = inv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float dt = 0.0f;
        for (uint c = lane; c < d; c += tg_size) {
            dt += (st[c] * inv) * qv[c];
        }
        red[lane] = dt;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint off = tg_size / 2u; off > 0u; off >>= 1) {
            if (lane < off) {
                red[lane] += red[lane + off];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (lane == 0u) {
            sc[s] = red[0] * scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0u) {
        float mx = sc[0];
        for (uint s = 1; s < n_states; ++s) {
            mx = max(mx, sc[s]);
        }
        float den = 0.0f;
        for (uint s = 0; s < n_states; ++s) {
            den += exp(sc[s] - mx);
        }
        for (uint s = 0; s < n_states; ++s) {
            weights[(ulong)tgid * n_states + s] = exp(sc[s] - mx) / den;
        }
    }
}

kernel void mix_apply(device const float* states [[buffer(0)]],
                      device const float* weights [[buffer(1)]],
                      device const float* invs [[buffer(2)]],
                      device float* out [[buffer(3)]],
                      constant uint& n_states [[buffer(4)]],
                      constant uint& nq [[buffer(5)]],
                      constant uint& d [[buffer(6)]],
                      uint gid [[thread_position_in_grid]]) {
    uint q = gid / d;
    uint c = gid % d;
    if (q >= nq) {
        return;
    }
    float acc = 0.0f;
    for (uint s = 0; s < n_states; ++s) {
        acc += weights[q * n_states + s] * (states[(ulong)s * d + c] * invs[s]);
    }
    out[gid] = acc;
}

// Weighted RMS over one row per threadgroup.
kernel void rms_norm_w_rows(device const float* x [[buffer(0)]],
                            device const float* w [[buffer(1)]],
                            device float* out [[buffer(2)]],
                            constant uint& d [[buffer(3)]],
                            constant float& eps [[buffer(4)]],
                            uint t [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_threadgroup]],
                            uint tg_size [[threads_per_threadgroup]]) {
    threadgroup float red[256];
    float ss = 0.0f;
    for (uint c = lane; c < d; c += tg_size) {
        float v = x[(ulong)t * d + c];
        ss += v * v;
    }
    red[lane] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = tg_size / 2u; off > 0u; off >>= 1) {
        if (lane < off) {
            red[lane] += red[lane + off];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv = 1.0f / sqrt(red[0] / (float)d + eps);
    for (uint c = lane; c < d; c += tg_size) {
        out[(ulong)t * d + c] = x[(ulong)t * d + c] * inv * w[c];
    }
}

kernel void residual_add(device const float* a [[buffer(0)]],
                         device const float* b [[buffer(1)]],
                         device float* out [[buffer(2)]],
                         constant uint& n [[buffer(3)]],
                         uint gid [[thread_position_in_grid]]) {
    if (gid >= n) {
        return;
    }
    out[gid] = a[gid] + b[gid];
}

// The attention tail's gate: x[i] *= sigmoid(gate[i]), in place.
kernel void sigmoid_mul(device const float* gate [[buffer(0)]],
                        device float* x [[buffer(1)]],
                        constant uint& n [[buffer(2)]],
                        uint gid [[thread_position_in_grid]]) {
    if (gid >= n) {
        return;
    }
    x[gid] *= 1.0f / (1.0f + exp(-gate[gid]));
}

// tau scaling on a global layer: every element of token t is multiplied by
// the scalar `scale[t]`. Rows are packed [token][row][row_len].
kernel void scale_rows(device const float* x [[buffer(0)]],
                       constant float* scale [[buffer(1)]],
                       device float* out [[buffer(2)]],
                       constant uint& rows_per_tok [[buffer(3)]],
                       constant uint& row_len [[buffer(4)]],
                       constant uint& n [[buffer(5)]],
                       uint gid [[thread_position_in_grid]]) {
    if (gid >= n) {
        return;
    }
    uint r = gid / row_len;
    uint t = r / rows_per_tok;
    out[gid] = x[gid] * scale[t];
}

// Scores for the attention block: (q.k)/sqrt(hd) + dot(rel_bias[age], r).
// Entries outside the causal range or the sliding window stay 0.
kernel void attn_scores(device const float* q [[buffer(0)]],
                        device const float* k [[buffer(1)]],
                        device const float* r [[buffer(2)]],
                        device const float* rel_bias [[buffer(3)]],
                        device float* out [[buffer(4)]],
                        constant uint& n_tok [[buffer(5)]],
                        constant uint& n_head [[buffer(6)]],
                        constant uint& n_kv [[buffer(7)]],
                        constant uint& hd [[buffer(8)]],
                        constant uint& n_rel [[buffer(9)]],
                        constant uint& extent [[buffer(10)]],
                        constant float& inv_sqrt_hd [[buffer(11)]],
                        constant uint& window [[buffer(12)]],
                        constant uint& swa [[buffer(13)]],
                        uint gid [[thread_position_in_grid]]) {
    uint total = n_tok * n_head * n_tok;
    if (gid >= total) {
        return;
    }
    uint t = gid / (n_head * n_tok);
    uint rem = gid % (n_head * n_tok);
    uint h = rem / n_tok;
    uint kk = rem % n_tok;
    uint idx = (t * n_head + h) * n_tok + kk;
    uint kmin = 0u;
    if (swa != 0u) {
        kmin = (t >= window - 1u) ? (t - (window - 1u)) : 0u;
    }
    if (kk > t || kk < kmin) {
        out[idx] = 0.0f;
        return;
    }
    uint grp = n_head / n_kv;
    uint kvh = h / grp;
    float raw = 0.0f;
    uint qb = (t * n_head + h) * hd;
    uint kb = (kk * n_kv + kvh) * hd;
    for (uint c = 0; c < hd; ++c) {
        raw += q[qb + c] * k[kb + c];
    }
    float b = 0.0f;
    uint age = t - kk;
    if (age < extent) {
        uint rb = age * n_rel;
        uint rbase = (t * n_head + h) * n_rel;
        for (uint c = 0; c < n_rel; ++c) {
            b += rel_bias[rb + c] * r[rbase + c];
        }
    }
    out[idx] = raw * inv_sqrt_hd + b;
}

// The sink competes as a key with value zero: one threadgroup per (token,
// head), lane 0 forms the softmax weights, then the lanes share the value sum.
kernel void attn_sink_sum(device const float* scores [[buffer(0)]],
                          device const float* v [[buffer(1)]],
                          device const float* sinks [[buffer(2)]],
                          device float* out [[buffer(3)]],
                          constant uint& n_tok [[buffer(4)]],
                          constant uint& n_head [[buffer(5)]],
                          constant uint& n_kv [[buffer(6)]],
                          constant uint& hd [[buffer(7)]],
                          constant uint& window [[buffer(8)]],
                          constant uint& swa [[buffer(9)]],
                          uint tgid [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_threadgroup]],
                          uint tg_size [[threads_per_threadgroup]]) {
    uint t = tgid / n_head;
    uint h = tgid % n_head;
    uint kmin = 0u;
    if (swa != 0u) {
        kmin = (t >= window - 1u) ? (t - (window - 1u)) : 0u;
    }
    if (t >= n_tok) {
        return;
    }
    threadgroup float w[1024];
    float sink = sinks[t * n_head + h];
    if (lane == 0u) {
        float mx = sink;
        for (uint kk = kmin; kk <= t; ++kk) {
            mx = max(mx, scores[(t * n_head + h) * n_tok + kk]);
        }
        float den = exp(sink - mx);
        for (uint kk = kmin; kk <= t; ++kk) {
            den += exp(scores[(t * n_head + h) * n_tok + kk] - mx);
        }
        float inv = 1.0f / den;
        for (uint kk = kmin; kk <= t; ++kk) {
            w[kk - kmin] = exp(scores[(t * n_head + h) * n_tok + kk] - mx) * inv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint grp = n_head / n_kv;
    uint kvh = h / grp;
    uint ob = (t * n_head + h) * hd;
    for (uint c = lane; c < hd; c += tg_size) {
        float acc = 0.0f;
        for (uint kk = kmin; kk <= t; ++kk) {
            acc += w[kk - kmin] * v[(kk * n_kv + kvh) * hd + c];
        }
        out[ob + c] = acc;
    }
}

kernel void dequant_q6k(device const uchar* w [[buffer(0)]],
                        device float* out [[buffer(1)]],
                        constant uint& n_blocks [[buffer(2)]],
                        uint gid [[thread_position_in_grid]]) {
    uint blk = gid >> 8;
    if (blk >= n_blocks) {
        return;
    }
    uint vi = gid & 255u;
    uint hf = vi >> 7;
    uint rem = vi & 127u;
    uint group = rem >> 5;
    uint l = rem & 31u;
    device const uchar* b = w + (ulong)blk * 210ul;
    ushort h = (ushort)b[208] | ((ushort)b[209] << 8);
    float d = f16_to_f32(h);
    uint ql = hf * 64u + l + ((group == 1u || group == 3u) ? 32u : 0u);
    uchar qlb = b[ql];
    uint nib = (group >= 2u) ? (uint)(qlb >> 4) : (uint)(qlb & 0x0fu);
    uint qhb = b[128u + hf * 32u + l];
    uint bits = (qhb >> (2u * group)) & 3u;
    int q = (int)(nib | (bits << 4)) - 32;
    uint is = 8u * hf + (l >> 4) + 2u * group;
    float sc = (float)(int8_t)b[192u + is];
    out[gid] = d * sc * (float)q;
}

kernel void dequant_iq4xs(device const uchar* w [[buffer(0)]],
                          constant float* kv [[buffer(1)]],
                          device float* out [[buffer(2)]],
                          constant uint& n_blocks [[buffer(3)]],
                          uint gid [[thread_position_in_grid]]) {
    uint blk = gid >> 8;
    if (blk >= n_blocks) {
        return;
    }
    uint vi = gid & 255u;
    uint ib = vi >> 5;
    uint j = vi & 31u;
    device const uchar* b = w + (ulong)blk * 136ul;
    ushort h = (ushort)b[0] | ((ushort)b[1] << 8);
    float d = f16_to_f32(h);
    ushort sh = (ushort)b[2] | ((ushort)b[3] << 8);
    uint sl = b[4u + ib / 2u];
    uint ls = (uint)((sl >> (4u * (ib % 2u))) & 0x0fu) | ((((uint)sh >> (2u * ib)) & 3u) << 4);
    float dl = d * float((int)ls - 32);
    uchar q = b[8u + ib * 16u + (j & 15u)];
    float v = (j < 16u) ? kv[q & 0x0fu] : kv[q >> 4];
    out[gid] = dl * v;
}

// One query token against a cached K/V set. The cache passed here is already
// the visible view (rows kmin..=pos of the absolute cache), last row = the
// current token, so the age of row i is (n-1-i) and `pos` below is n-1.
// Scores: (q.k)/sqrt(hd) + dot(rel_bias[age], r); the sink logit joins the
// softmax but contributes no value. One threadgroup per head, `hd` lanes.
// Threadgroup memory bounds n at 2048 rows.
kernel void attn_decode(device const float* q [[buffer(0)]],
                        device const float* rel [[buffer(1)]],
                        device const float* kcache [[buffer(2)]],
                        device const float* vcache [[buffer(3)]],
                        device const float* rel_bias [[buffer(4)]],
                        device const float* sink [[buffer(5)]],
                        device float* out [[buffer(6)]],
                        constant uint& n_head [[buffer(7)]],
                        constant uint& n_kv [[buffer(8)]],
                        constant uint& hd [[buffer(9)]],
                        constant uint& n_rel [[buffer(10)]],
                        constant uint& extent [[buffer(11)]],
                        constant uint& pos [[buffer(12)]],
                        constant uint& kmin [[buffer(13)]],
                        constant float& inv_sqrt_hd [[buffer(14)]],
                        uint h [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_threadgroup]],
                        uint tg [[threads_per_threadgroup]]) {
    threadgroup float w[2048];
    threadgroup float red[128];
    if (h >= n_head || tg > 128u) {
        return;
    }
    uint n = pos - kmin + 1u;
    uint kvh = h / (n_head / n_kv);
    device const float* qv = q + (ulong)h * hd;
    device const float* rv = rel + (ulong)h * n_rel;
    float mx = -1e30f;
    for (uint i = lane; i < n; i += tg) {
        uint age = pos - (kmin + i);
        float b = 0.0f;
        if (age < extent) {
            float sb = 0.0f;
            for (uint c = 0; c < n_rel; ++c) {
                sb += rel_bias[(ulong)age * n_rel + c] * rv[c];
            }
            b = sb;
        }
        float acc = 0.0f;
        device const float* kv = kcache + (ulong)(kmin + i) * (n_kv * hd) + (ulong)kvh * hd;
        for (uint c = 0; c < hd; ++c) {
            acc += qv[c] * kv[c];
        }
        float sc = acc * inv_sqrt_hd + b;
        w[i] = sc;
        mx = max(mx, sc);
    }
    red[lane] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = tg / 2u; off > 0u; off >>= 1) {
        if (lane < off) {
            red[lane] = max(red[lane], red[lane + off]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float m = max(red[0], sink[h]);
    float sm = 0.0f;
    for (uint i = lane; i < n; i += tg) {
        w[i] = exp(w[i] - m);
        sm += w[i];
    }
    red[lane] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = tg / 2u; off > 0u; off >>= 1) {
        if (lane < off) {
            red[lane] += red[lane + off];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv = 1.0f / (red[0] + exp(sink[h] - m));
    for (uint i = lane; i < n; i += tg) {
        w[i] *= inv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint c = lane; c < hd; c += tg) {
        float acc = 0.0f;
        for (uint i = 0; i < n; ++i) {
            acc += w[i] * vcache[(ulong)(kmin + i) * (n_kv * hd) + (ulong)kvh * hd + c];
        }
        out[(ulong)h * hd + c] = acc;
    }
}

// Flash-decoding split of `attn_decode`. One threadgroup per (head, chunk):
// `nsplit` chunks cover the visible window, so the serial walk over n inside a
// threadgroup shortens by `nsplit` and the grid grows from n_head to
// n_head * nsplit threadgroups. Each chunk writes an UNNORMALISED partial -
// its own max `pm`, the sum of exp against that max `pl`, and the weighted
// value accumulation `pacc` - and `attn_decode_merge` folds the partials and
// the sink with the standard log-sum-exp combine. The pair is exact against
// `attn_decode` in exact arithmetic; only f32 reassociation differs.
kernel void attn_decode_split(device const float* q [[buffer(0)]],
                              device const float* rel [[buffer(1)]],
                              device const float* kcache [[buffer(2)]],
                              device const float* vcache [[buffer(3)]],
                              device const float* rel_bias [[buffer(4)]],
                              device float* pm [[buffer(5)]],
                              device float* pl [[buffer(6)]],
                              device float* pacc [[buffer(7)]],
                              constant uint& n_head [[buffer(8)]],
                              constant uint& n_kv [[buffer(9)]],
                              constant uint& hd [[buffer(10)]],
                              constant uint& n_rel [[buffer(11)]],
                              constant uint& extent [[buffer(12)]],
                              constant uint& pos [[buffer(13)]],
                              constant uint& kmin [[buffer(14)]],
                              constant float& inv_sqrt_hd [[buffer(15)]],
                              constant uint& nsplit [[buffer(16)]],
                              uint g [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_threadgroup]],
                              uint tg [[threads_per_threadgroup]]) {
    // Sized to the CHUNK, not to the window. `attn_decode` carries w[2048] so
    // that one threadgroup can hold the whole visible set; here the point is to
    // fit many threadgroups per core, and 2048 floats would cost 8.7 KB each
    // and cap occupancy at three threadgroups against the 32 KB per-core
    // threadgroup memory. 256 floats is 1.5 KB with `red`, so six fit. The
    // host must therefore keep ceil(n/nsplit) <= ATTN_SPLIT_CHUNK_MAX; the
    // guard below only keeps an out-of-contract launch from reading past the
    // array, it does not make the answer right.
    threadgroup float w[256];
    threadgroup float red[128];
    uint h = g / max(nsplit, 1u);
    uint sp = g - h * max(nsplit, 1u);
    uint n = pos - kmin + 1u;
    uint chunk = (n + max(nsplit, 1u) - 1u) / max(nsplit, 1u);
    if (tg > 128u || nsplit == 0u || g >= n_head * nsplit || chunk > 256u) {
        return;
    }
    uint lo = sp * chunk;
    uint hi = min(n, lo + chunk);
    uint slot = h * nsplit + sp;
    if (lo >= hi) {
        // An empty chunk still has to write, or the merge reads stale memory.
        if (lane == 0u) {
            pm[slot] = -1e30f;
            pl[slot] = 0.0f;
        }
        for (uint c = lane; c < hd; c += tg) {
            pacc[(ulong)slot * hd + c] = 0.0f;
        }
        return;
    }
    uint m_rows = hi - lo;
    uint kvh = h / (n_head / n_kv);
    device const float* qv = q + (ulong)h * hd;
    device const float* rv = rel + (ulong)h * n_rel;
    float mx = -1e30f;
    for (uint i = lane; i < m_rows; i += tg) {
        uint row = lo + i;
        uint age = pos - (kmin + row);
        float b = 0.0f;
        if (age < extent) {
            float sb = 0.0f;
            for (uint c = 0; c < n_rel; ++c) {
                sb += rel_bias[(ulong)age * n_rel + c] * rv[c];
            }
            b = sb;
        }
        float acc = 0.0f;
        device const float* kv = kcache + (ulong)(kmin + row) * (n_kv * hd) + (ulong)kvh * hd;
        for (uint c = 0; c < hd; ++c) {
            acc += qv[c] * kv[c];
        }
        float sc = acc * inv_sqrt_hd + b;
        w[i] = sc;
        mx = max(mx, sc);
    }
    red[lane] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = tg / 2u; off > 0u; off >>= 1) {
        if (lane < off) {
            red[lane] = max(red[lane], red[lane + off]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // The chunk's own max, WITHOUT the sink: the sink joins once, at the merge.
    float m = red[0];
    // Every lane must have READ red[0] before lane 0 overwrites it with its
    // partial sum below. A 128-lane threadgroup is four SIMD groups and only
    // each group is lockstep, so without this barrier the group holding lane 0
    // can run ahead and the other three read the SUM as their max. Measured:
    // without it, 4 of 20 runs of the same fixed inputs disagreed with
    // attn_decode (relative max up to 0.628) while the other 16 matched to
    // 7.2e-7.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sm = 0.0f;
    for (uint i = lane; i < m_rows; i += tg) {
        w[i] = exp(w[i] - m);
        sm += w[i];
    }
    red[lane] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = tg / 2u; off > 0u; off >>= 1) {
        if (lane < off) {
            red[lane] += red[lane + off];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0u) {
        pm[slot] = m;
        pl[slot] = red[0];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint c = lane; c < hd; c += tg) {
        float acc = 0.0f;
        for (uint i = 0; i < m_rows; ++i) {
            acc += w[i] * vcache[(ulong)(kmin + lo + i) * (n_kv * hd) + (ulong)kvh * hd + c];
        }
        pacc[(ulong)slot * hd + c] = acc;
    }
}

// Fold `nsplit` partials per head, with the sink logit, into the output row.
kernel void attn_decode_merge(device const float* pm [[buffer(0)]],
                              device const float* pl [[buffer(1)]],
                              device const float* pacc [[buffer(2)]],
                              device const float* sink [[buffer(3)]],
                              device float* out [[buffer(4)]],
                              constant uint& n_head [[buffer(5)]],
                              constant uint& hd [[buffer(6)]],
                              constant uint& nsplit [[buffer(7)]],
                              uint h [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_threadgroup]],
                              uint tg [[threads_per_threadgroup]]) {
    if (h >= n_head || nsplit == 0u) {
        return;
    }
    // nsplit is small (8 by default, 64 at most), so every lane repeating the
    // fold is cheaper than a threadgroup reduction and needs no barrier.
    float mglob = sink[h];
    for (uint s = 0; s < nsplit; ++s) {
        float ms = pm[h * nsplit + s];
        if (pl[h * nsplit + s] > 0.0f) {
            mglob = max(mglob, ms);
        }
    }
    float denom = exp(sink[h] - mglob);
    for (uint s = 0; s < nsplit; ++s) {
        float ls = pl[h * nsplit + s];
        if (ls > 0.0f) {
            denom += ls * exp(pm[h * nsplit + s] - mglob);
        }
    }
    float inv = 1.0f / denom;
    for (uint c = lane; c < hd; c += tg) {
        float acc = 0.0f;
        for (uint s = 0; s < nsplit; ++s) {
            uint slot = h * nsplit + s;
            if (pl[slot] > 0.0f) {
                acc += pacc[(ulong)slot * hd + c] * exp(pm[slot] - mglob);
            }
        }
        out[(ulong)h * hd + c] = acc * inv;
    }
}
"#;
