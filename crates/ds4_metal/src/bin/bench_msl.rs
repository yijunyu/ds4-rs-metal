/// Round 45's bench-only kernel variants. Appended to `MATVEC_MSL` so they
/// share its `f16_to_f32` and so `inkling2_msl.rs` - a file another session
/// edits - is not touched by this round. Each variant is the shipping kernel
/// with ONE thing changed: which address space the dequantisation tables and
/// the activation vector live in.
///
/// The cooperative copy and its barrier sit BEFORE the `row >= rows` early
/// return on purpose. A thread that returns early never reaches a barrier, and
/// a threadgroup barrier that some threads skip is undefined - which is the
/// defect class round 35 measured (4 of 20 runs of identical inputs disagreeing
/// by up to 0.628). At these shapes no thread returns, so the order costs
/// nothing and removes the hazard outright.
pub const BENCH_MSL: &str = r#"

// ---- arm B: tables in threadgroup, x in constant -------------------------
kernel void bench_iq2xxs_tg(device const uchar* w [[buffer(0)]],
                            constant float* x [[buffer(1)]],
                            constant ulong* grid [[buffer(2)]],
                            constant uchar* ksigns [[buffer(3)]],
                            device float* out [[buffer(4)]],
                            constant uint& rows [[buffer(5)]],
                            constant uint& blocks_per_row [[buffer(6)]],
                            uint gid [[thread_position_in_grid]],
                            uint lid [[thread_position_in_threadgroup]]) {
    threadgroup ulong tgrid[256];
    threadgroup uchar tsigns[128];
    tgrid[lid] = grid[lid];
    if (lid < 128u) { tsigns[lid] = ksigns[lid]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint row = gid / 8u;
    uint seg = gid % 8u;
    if (row >= rows) { return; }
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
                ulong g = tgrid[idx];
                uchar signs = tsigns[(aux_s >> (7u * k)) & 127u];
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
    if (seg == 0u) { out[row] = acc; }
}

// ---- arm C: tables and x all in device -----------------------------------
kernel void bench_iq2xxs_dev(device const uchar* w [[buffer(0)]],
                             device const float* x [[buffer(1)]],
                             device const ulong* grid [[buffer(2)]],
                             device const uchar* ksigns [[buffer(3)]],
                             device float* out [[buffer(4)]],
                             constant uint& rows [[buffer(5)]],
                             constant uint& blocks_per_row [[buffer(6)]],
                             uint gid [[thread_position_in_grid]]) {
    uint row = gid / 8u;
    uint seg = gid % 8u;
    if (row >= rows) { return; }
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
    if (seg == 0u) { out[row] = acc; }
}

// ---- arm D: tables in threadgroup, x in device ----------------------------
kernel void bench_iq2xxs_tgdev(device const uchar* w [[buffer(0)]],
                               device const float* x [[buffer(1)]],
                               device const ulong* grid [[buffer(2)]],
                               device const uchar* ksigns [[buffer(3)]],
                               device float* out [[buffer(4)]],
                               constant uint& rows [[buffer(5)]],
                               constant uint& blocks_per_row [[buffer(6)]],
                               uint gid [[thread_position_in_grid]],
                               uint lid [[thread_position_in_threadgroup]]) {
    threadgroup ulong tgrid[256];
    threadgroup uchar tsigns[128];
    tgrid[lid] = grid[lid];
    if (lid < 128u) { tsigns[lid] = ksigns[lid]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint row = gid / 8u;
    uint seg = gid % 8u;
    if (row >= rows) { return; }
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
                ulong g = tgrid[idx];
                uchar signs = tsigns[(aux_s >> (7u * k)) & 127u];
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
    if (seg == 0u) { out[row] = acc; }
}

// ---- IQ3_XXS arms: the `down` projection -------------------------------

kernel void bench_iq3xxs_tg(device const uchar* w [[buffer(0)]],
                   constant float* x [[buffer(1)]],
                   constant uint* grid [[buffer(2)]],
                   constant uchar* ksigns [[buffer(3)]],
                   device float* out [[buffer(4)]],
                   constant uint& rows [[buffer(5)]],
                   constant uint& blocks_per_row [[buffer(6)]],
                   uint gid [[thread_position_in_grid]],
                   uint lid [[thread_position_in_threadgroup]]) {
    threadgroup uint tgrid[256];
    threadgroup uchar tsigns[128];
    tgrid[lid] = grid[lid];
    if (lid < 128u) { tsigns[lid] = ksigns[lid]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row = gid / 8u;
    uint seg = gid % 8u;
    if (row >= rows) { return; }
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
                uchar signs = tsigns[(aux >> (7u * l)) & 127u];
                uint qbase = 2u + 8u * ib32 + 2u * l;
                uint g1 = tgrid[(uint)blk[qbase]];
                uint g2 = tgrid[(uint)blk[qbase + 1]];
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
    if (seg == 0u) { out[row] = acc; }
}

kernel void bench_iq3xxs_dev(device const uchar* w [[buffer(0)]],
                   device const float* x [[buffer(1)]],
                   device const uint* grid [[buffer(2)]],
                   device const uchar* ksigns [[buffer(3)]],
                   device float* out [[buffer(4)]],
                   constant uint& rows [[buffer(5)]],
                   constant uint& blocks_per_row [[buffer(6)]],
                   uint gid [[thread_position_in_grid]]) {

    uint row = gid / 8u;
    uint seg = gid % 8u;
    if (row >= rows) { return; }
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
    if (seg == 0u) { out[row] = acc; }
}

kernel void bench_iq3xxs_tgdev(device const uchar* w [[buffer(0)]],
                   device const float* x [[buffer(1)]],
                   device const uint* grid [[buffer(2)]],
                   device const uchar* ksigns [[buffer(3)]],
                   device float* out [[buffer(4)]],
                   constant uint& rows [[buffer(5)]],
                   constant uint& blocks_per_row [[buffer(6)]],
                   uint gid [[thread_position_in_grid]],
                   uint lid [[thread_position_in_threadgroup]]) {
    threadgroup uint tgrid[256];
    threadgroup uchar tsigns[128];
    tgrid[lid] = grid[lid];
    if (lid < 128u) { tsigns[lid] = ksigns[lid]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row = gid / 8u;
    uint seg = gid % 8u;
    if (row >= rows) { return; }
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
                uchar signs = tsigns[(aux >> (7u * l)) & 127u];
                uint qbase = 2u + 8u * ib32 + 2u * l;
                uint g1 = tgrid[(uint)blk[qbase]];
                uint g2 = tgrid[(uint)blk[qbase + 1]];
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
    if (seg == 0u) { out[row] = acc; }
}


// Round 53: an empty kernel, so a command buffer's cost can be measured with no
// bytes read and no arithmetic done. One thread, one store - the store exists
// only so the dispatch cannot be elided.
kernel void bench_noop(
    device float* out [[buffer(0)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid == 0u) { out[0] = 1.0f; }
}
"#;

// Cargo auto-discovers src/bin/*.rs as a binary; this file is a module imported
// by expert_matvec_bench.rs, so give that accidental binary an empty main.
fn main() {}
