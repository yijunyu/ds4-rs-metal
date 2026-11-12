// Hand-written V4.1 kernels that the tile-rs emitter does not generate.
//
// Kept OUT of benchmarks/ds4_msl/emitted_v41/v41.metal, which is generated and
// says DO NOT EDIT; build.rs concatenates this file after it. Everything here
// may use the emitted file's types and tables because it compiles in the same
// Metal library.
//
// q5_K grouped: one dispatch for the eight attention-output groups.
// q5_K loadonly: a GARBAGE-returning diagnostic that prices loads against the
//                dequant arithmetic (tests/v41_q5k_microbench.rs).
// q5_K fast: llama.cpp's algebra -- min term hoisted to dmin*sm*sum(y) and the
//            block scale applied after the sum, not per weight.

struct block_q5_K_ext {
    half d;
    half dmin;
    uchar scales[12];
    uchar qh[32];
    uchar qs[128];
};

kernel void ds4_laguna_q5_K_matvec_grouped_f32(
    device const  char* p0 [[ buffer(0) ]],
    device const  float* p1 [[ buffer(1) ]],
    device  float* p2 [[ buffer(2) ]],
    constant uint&  in_dim       [[ buffer(3) ]],
    constant uint&  out_dim      [[ buffer(4) ]],
    constant uint&  n_tokens     [[ buffer(5) ]],
    constant ulong& row_bytes    [[ buffer(6) ]],
    constant uint&  rank         [[ buffer(7) ]],
    uint3 tgpig    [[ threadgroup_position_in_grid ]],
    uint tid       [[ thread_index_in_threadgroup ]],
    uint simd_lane [[ thread_index_in_simdgroup ]],
    uint simd_id   [[ simdgroup_index_in_threadgroup ]]
)
{

    constexpr short NSG = 2;
    constexpr short nr0 = 2;
    constexpr int   QK_K = 256;
    constexpr uint  Q5K_BLOCK_BYTES = 176u; // half d + half dmin + u8 scales[12] + u8 qh[32] + u8 qs[128]

    const uint row0 = ((uint)tgpig.x * (uint)NSG + (uint)simd_id) * (uint)nr0;
    const uint token = tgpig.y;
    if (row0 >= out_dim || token >= n_tokens) return;
    // Grouped layout: rows [0, rank) read group 0's slice of the input,
    // rows [rank, 2*rank) group 1, and so on. The dequant below is the
    // ungrouped kernel's, byte for byte, so a row's sum is unchanged.
    const uint groups = out_dim / rank;
    const uint group  = row0 / rank;

    const int nb = (int)(in_dim / QK_K);
    device const float *y = p1 + ((uint64_t)token * (uint64_t)groups + (uint64_t)group) * in_dim;
    float sums[2] = { 0.0f, 0.0f }; // nr0

    for (int ib = 0; ib < nb; ib++) {
        device const float *yb = y + (uint)ib * QK_K;
        // This lane's one value out of each of the eight sub-blocks,
        // read ONCE and reused by both rows.
        float xl[8];
        xl[0] = yb[0u + simd_lane];
        xl[1] = yb[32u + simd_lane];
        xl[2] = yb[64u + simd_lane];
        xl[3] = yb[96u + simd_lane];
        xl[4] = yb[128u + simd_lane];
        xl[5] = yb[160u + simd_lane];
        xl[6] = yb[192u + simd_lane];
        xl[7] = yb[224u + simd_lane];
        for (short r = 0; r < nr0 && row0 + (uint)r < out_dim; r++) {
            device const char  *blk = p0 + (uint64_t)(row0 + (uint)r) * row_bytes
                                        + (uint)ib * Q5K_BLOCK_BYTES;
            device const half  *dh  = (device const half  *)(blk +  0u);
            device const uchar *sc  = (device const uchar *)(blk +  4u);
            device const uchar *qh  = (device const uchar *)(blk + 16u);
            device const uchar *qs  = (device const uchar *)(blk + 48u);
            const float d    = (float)dh[0];
            const float dmin = (float)dh[1];
            // One qh byte carries this lane's high bit for ALL eight sub-blocks.
            const uint hbits = (uint)qh[simd_lane];
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            {
                const float sd = (float)(sc[0] & 63u);
                const float sm = (float)(sc[4] & 63u);
                uint v = ((uint)qs[0u + simd_lane] >> 0u) & 0x0Fu;
                v += ((hbits & 1u) != 0u) ? 16u : 0u;
                a0 += (d * sd * (float)v - dmin * sm) * xl[0];
            }
            {
                const float sd = (float)(sc[1] & 63u);
                const float sm = (float)(sc[5] & 63u);
                uint v = ((uint)qs[0u + simd_lane] >> 4u) & 0x0Fu;
                v += ((hbits & 2u) != 0u) ? 16u : 0u;
                a1 += (d * sd * (float)v - dmin * sm) * xl[1];
            }
            {
                const float sd = (float)(sc[2] & 63u);
                const float sm = (float)(sc[6] & 63u);
                uint v = ((uint)qs[32u + simd_lane] >> 0u) & 0x0Fu;
                v += ((hbits & 4u) != 0u) ? 16u : 0u;
                a2 += (d * sd * (float)v - dmin * sm) * xl[2];
            }
            {
                const float sd = (float)(sc[3] & 63u);
                const float sm = (float)(sc[7] & 63u);
                uint v = ((uint)qs[32u + simd_lane] >> 4u) & 0x0Fu;
                v += ((hbits & 8u) != 0u) ? 16u : 0u;
                a3 += (d * sd * (float)v - dmin * sm) * xl[3];
            }
            {
                const float sd = (float)((sc[8] & 0x0Fu) | (((uint)sc[0] >> 6) << 4));
                const float sm = (float)(((uint)sc[8] >> 4) | (((uint)sc[4] >> 6) << 4));
                uint v = ((uint)qs[64u + simd_lane] >> 0u) & 0x0Fu;
                v += ((hbits & 16u) != 0u) ? 16u : 0u;
                a0 += (d * sd * (float)v - dmin * sm) * xl[4];
            }
            {
                const float sd = (float)((sc[9] & 0x0Fu) | (((uint)sc[1] >> 6) << 4));
                const float sm = (float)(((uint)sc[9] >> 4) | (((uint)sc[5] >> 6) << 4));
                uint v = ((uint)qs[64u + simd_lane] >> 4u) & 0x0Fu;
                v += ((hbits & 32u) != 0u) ? 16u : 0u;
                a1 += (d * sd * (float)v - dmin * sm) * xl[5];
            }
            {
                const float sd = (float)((sc[10] & 0x0Fu) | (((uint)sc[2] >> 6) << 4));
                const float sm = (float)(((uint)sc[10] >> 4) | (((uint)sc[6] >> 6) << 4));
                uint v = ((uint)qs[96u + simd_lane] >> 0u) & 0x0Fu;
                v += ((hbits & 64u) != 0u) ? 16u : 0u;
                a2 += (d * sd * (float)v - dmin * sm) * xl[6];
            }
            {
                const float sd = (float)((sc[11] & 0x0Fu) | (((uint)sc[3] >> 6) << 4));
                const float sm = (float)(((uint)sc[11] >> 4) | (((uint)sc[7] >> 6) << 4));
                uint v = ((uint)qs[96u + simd_lane] >> 4u) & 0x0Fu;
                v += ((hbits & 128u) != 0u) ? 16u : 0u;
                a3 += (d * sd * (float)v - dmin * sm) * xl[7];
            }
            sums[r] += (a0 + a1) + (a2 + a3);
        }
    }

    for (short r = 0; r < nr0 && row0 + (uint)r < out_dim; r++) {
        const float sum = simd_sum(sums[r]);
        if (simd_lane == 0u) {
            p2[(uint64_t)token * out_dim + row0 + (uint)r] = sum;
        }
    }
}


// llama.cpp's q5_K matvec structure, on this file's signature. The saving is
// algebraic, not precision tricks: the min term is `dmin * sm * sum(y)` with
// `sum(y)` shared across the rows of a block, and the quantised value is
// multiplied by y BEFORE its block scale is applied, so the per-weight work is
// one multiply-add instead of a scale, a subtract and a multiply. Rounding can
// differ from the naive kernel; tests/v41_q5k_microbench.rs measures by how
// much before anything ships.
kernel void ds4_laguna_q5_K_matvec_fast_f32(
    device const  char* p0 [[ buffer(0) ]],
    device const  float* p1 [[ buffer(1) ]],
    device  float* p2 [[ buffer(2) ]],
    constant uint&  in_dim       [[ buffer(3) ]],
    constant uint&  out_dim      [[ buffer(4) ]],
    constant uint&  n_tokens     [[ buffer(5) ]],
    constant ulong& row_bytes    [[ buffer(6) ]],
    constant uint&  rank         [[ buffer(7) ]],
    uint3 tgpig    [[ threadgroup_position_in_grid ]],
    uint tid_unused [[ thread_index_in_threadgroup ]],
    uint tiisg     [[ thread_index_in_simdgroup ]],
    uint sgitg     [[ simdgroup_index_in_threadgroup ]]
)
{
    constexpr short NSG = 2;
    constexpr short nr0 = 2;
    constexpr int   QK_K = 256;
    const int nb = (int)(in_dim / QK_K);
    const int first_row = (int)((tgpig.x * NSG + sgitg) * nr0);
    if (first_row >= (int)out_dim || tgpig.y >= n_tokens) return;

    device const block_q5_K_ext * x =
        (device const block_q5_K_ext *)(p0 + (uint64_t)first_row * row_bytes);
    // Grouped layout: row0 / rank selects the input slice the row reads.
    const uint group = (uint)first_row / rank;
    device const float * yy = p1 + ((uint64_t)tgpig.y * (uint64_t)(out_dim / rank) + group) * in_dim;

    float sumf[nr0] = {0.f, 0.f};
    float yl[16], yh[16];

    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    const short tid = (short)(tiisg/4);
    const short ix  = (short)(tiisg%4);
    const short iq  = (short)(tid/4);
    const short ir  = (short)(tid%4);

    const short l0 = (short)(8*ir);
    const short q_offset = (short)(32*iq + l0);
    const short y_offset = (short)(64*iq + l0);

    const uint8_t hm1 = (uint8_t)(1u << (2*iq));
    const uint8_t hm2 = (uint8_t)(hm1 << 1);
    const uint8_t hm3 = (uint8_t)(hm1 << 4);
    const uint8_t hm4 = (uint8_t)(hm2 << 4);

    uint16_t sc16[4];
    thread const uint8_t * sc8 = (thread const uint8_t *)sc16;

    device const float * y1 = yy + ix*QK_K + y_offset;

    for (int i = ix; i < nb; i += 4) {
        device const uint8_t * q1 = x[i].qs + q_offset;
        device const uint8_t * qh = x[i].qh + l0;
        device const half * dh = &x[i].d;
        device const uint16_t * a = (device const uint16_t *)x[i].scales + iq;

        device const float * y2 = y1 + 128;
        float4 sumy = {0.f, 0.f, 0.f, 0.f};
        for (short l = 0; l < 8; ++l) {
            yl[l+0] = y1[l+ 0]; sumy[0] += yl[l+0];
            yl[l+8] = y1[l+32]; sumy[1] += yl[l+8];
            yh[l+0] = y2[l+ 0]; sumy[2] += yh[l+0];
            yh[l+8] = y2[l+32]; sumy[3] += yh[l+8];
        }

        for (short row = 0; row < nr0; ++row) {
            device const uint8_t * q2 = q1 + 64;

            sc16[0] = a[0] & kmask1;
            sc16[1] = a[2] & kmask1;
            sc16[2] = (uint16_t)(((a[4] >> 0) & kmask2) | ((a[0] & kmask3) >> 2));
            sc16[3] = (uint16_t)(((a[4] >> 4) & kmask2) | ((a[2] & kmask3) >> 2));

            float4 acc1 = {0.f, 0.f, 0.f, 0.f};
            float4 acc2 = {0.f, 0.f, 0.f, 0.f};
            for (short l = 0; l < 8; ++l) {
                uint8_t h = qh[l];
                acc1[0] += yl[l+0] * (q1[l] & 0x0F);
                acc1[1] += yl[l+8] * (q1[l] & 0xF0);
                acc1[2] += yh[l+0] * (q2[l] & 0x0F);
                acc1[3] += yh[l+8] * (q2[l] & 0xF0);
                acc2[0] += (h & hm1) ? yl[l+0] : 0.f;
                acc2[1] += (h & hm2) ? yl[l+8] : 0.f;
                acc2[2] += (h & hm3) ? yh[l+0] : 0.f;
                acc2[3] += (h & hm4) ? yh[l+8] : 0.f;
            }

            sumf[row] += dh[0] * (sc8[0] * (acc1[0]      + 16.f*acc2[0]) +
                                  sc8[1] * (acc1[1]/16.f + 16.f*acc2[1]) +
                                  sc8[4] * (acc1[2]      + 16.f*acc2[2]) +
                                  sc8[5] * (acc1[3]/16.f + 16.f*acc2[3])) -
                         dh[1] * (sumy[0] * sc8[2] + sumy[1] * sc8[3] +
                                  sumy[2] * sc8[6] + sumy[3] * sc8[7]);

            q1 += row_bytes;
            qh += row_bytes;
            dh += row_bytes/2;
            a  += row_bytes/2;
        }

        y1 += 4 * QK_K;
    }

    device float * dst_f32 = p2 + (uint64_t)tgpig.y * out_dim;
    for (short row = 0; row < nr0 && first_row + row < (int)out_dim; ++row) {
        const float tot = simd_sum(sumf[row]);
        if (tiisg == 0u) {
            dst_f32[first_row + row] = tot;
        }
    }
    (void)tid_unused;
}

kernel void ds4_laguna_q5_K_matvec_fast_r_f32(
    device const  char* p0 [[ buffer(0) ]],
    device const  float* p1 [[ buffer(1) ]],
    device  float* p2 [[ buffer(2) ]],
    constant uint&  in_dim       [[ buffer(3) ]],
    constant uint&  out_dim      [[ buffer(4) ]],
    constant uint&  n_tokens     [[ buffer(5) ]],
    constant ulong& row_bytes    [[ buffer(6) ]],
    constant uint&  rank         [[ buffer(7) ]],
    uint3 tgpig    [[ threadgroup_position_in_grid ]],
    uint tid_unused [[ thread_index_in_threadgroup ]],
    uint tiisg     [[ thread_index_in_simdgroup ]],
    uint sgitg     [[ simdgroup_index_in_threadgroup ]]
)
{
    constexpr short NSG = 2;
    constexpr short nr0 = 2;
    constexpr int   QK_K = 256;
    const int nb = (int)(in_dim / QK_K);
    const int first_row = (int)((tgpig.x * NSG + sgitg) * nr0);
    if (first_row >= (int)out_dim || tgpig.y >= n_tokens) return;

    device const block_q5_K_ext * x =
        (device const block_q5_K_ext *)(p0 + (uint64_t)first_row * row_bytes);
    // Grouped layout: row0 / rank selects the input slice the row reads.
    const uint group = (uint)first_row / rank;
    device const float * yy = p1 + ((uint64_t)tgpig.y * (uint64_t)(out_dim / rank) + group) * in_dim;

    float sumf[nr0] = {0.f, 0.f};
    float yl[16], yh[16];

    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    const short tid = (short)(tiisg/4);
    const short ix  = (short)(tiisg%4);
    const short iq  = (short)(tid/4);
    const short ir  = (short)(tid%4);

    const short l0 = (short)(8*ir);
    const short q_offset = (short)(32*iq + l0);
    const short y_offset = (short)(64*iq + l0);

    const uint8_t hm1 = (uint8_t)(1u << (2*iq));
    const uint8_t hm2 = (uint8_t)(hm1 << 1);
    const uint8_t hm3 = (uint8_t)(hm1 << 4);
    const uint8_t hm4 = (uint8_t)(hm2 << 4);

    uint16_t sc16[4];
    thread const uint8_t * sc8 = (thread const uint8_t *)sc16;

    device const float * y1 = yy + ix*QK_K + y_offset;

    for (int i = ix; i < nb; i += 4) {
        device const uint8_t * q1 = x[i].qs + q_offset;
        device const uint8_t * qh = x[i].qh + l0;
        device const half * dh = &x[i].d;
        device const uint16_t * a = (device const uint16_t *)x[i].scales + iq;

        device const float * y2 = y1 + 128;
        float4 sumy = {0.f, 0.f, 0.f, 0.f};
        for (short l = 0; l < 8; ++l) {
            yl[l+0] = y1[l+ 0]; sumy[0] += yl[l+0];
            yl[l+8] = y1[l+32]; sumy[1] += yl[l+8];
            yh[l+0] = y2[l+ 0]; sumy[2] += yh[l+0];
            yh[l+8] = y2[l+32]; sumy[3] += yh[l+8];
        }

        for (short row = 0; row < nr0; ++row) {
            device const uint8_t * q2 = q1 + 64;

            sc16[0] = a[0] & kmask1;
            sc16[1] = a[2] & kmask1;
            sc16[2] = (uint16_t)(((a[4] >> 0) & kmask2) | ((a[0] & kmask3) >> 2));
            sc16[3] = (uint16_t)(((a[4] >> 4) & kmask2) | ((a[2] & kmask3) >> 2));

            float4 acc1 = {0.f, 0.f, 0.f, 0.f};
            float4 acc2 = {0.f, 0.f, 0.f, 0.f};
            for (short l = 0; l < 8; ++l) {
                uint8_t h = qh[l];
                acc1[0] += yl[l+0] * (q1[l] & 0x0F);
                acc1[1] += yl[l+8] * (q1[l] & 0xF0);
                acc1[2] += yh[l+0] * (q2[l] & 0x0F);
                acc1[3] += yh[l+8] * (q2[l] & 0xF0);
                acc2[0] += (h & hm1) ? yl[l+0] : 0.f;
                acc2[1] += (h & hm2) ? yl[l+8] : 0.f;
                acc2[2] += (h & hm3) ? yh[l+0] : 0.f;
                acc2[3] += (h & hm4) ? yh[l+8] : 0.f;
            }

            sumf[row] += dh[0] * (sc8[0] * (acc1[0]      + 16.f*acc2[0]) +
                                  sc8[1] * (acc1[1]/16.f + 16.f*acc2[1]) +
                                  sc8[4] * (acc1[2]      + 16.f*acc2[2]) +
                                  sc8[5] * (acc1[3]/16.f + 16.f*acc2[3])) -
                         dh[1] * (sumy[0] * sc8[2] + sumy[1] * sc8[3] +
                                  sumy[2] * sc8[6] + sumy[3] * sc8[7]);

            q1 += row_bytes;
            qh += row_bytes;
            dh += row_bytes/2;
            a  += row_bytes/2;
        }

        y1 += 4 * QK_K;
    }

    device float * dst_f32 = p2 + (uint64_t)tgpig.y * out_dim;
    for (short row = 0; row < nr0 && first_row + row < (int)out_dim; ++row) {
        const float tot = simd_sum(sumf[row]);
        if (tiisg == 0u) {
            // The BF16 round, fused: `kernel_dsv41_bf16_linear`'s exact
            // round-to-nearest-even, so the separate pass can be dropped.
            uint bits = as_type<uint>(tot);
            if ((bits & 0x7f800000u) != 0x7f800000u) {
                bits += 0x7fffu + ((bits >> 16u) & 1u);
            }
            dst_f32[first_row + row] = as_type<float>(bits & 0xffff0000u);
        }
    }
    (void)tid_unused;
}
