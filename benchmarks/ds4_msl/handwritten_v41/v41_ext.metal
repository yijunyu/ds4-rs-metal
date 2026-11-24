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

// Index 601. 600 is the upstream NSG constant (`FC_mul_mv_nsg`); 601 is ours
// alone, so a host that specialises an upstream kernel never has to supply a
// constant that kernel does not declare. Read only by the slots6 pair kernel
// below, to price its rows-per-simdgroup without a rebuild.
constant short ds4_slots6_pair_nr0 [[function_constant(601)]];
// Index 600, the same index the upstream kernels use for NSG, declared here so
// OUR slots6 pair reads its threadgroup height from the host too. 600 and 601 are
// both needed because the lever is the PRODUCT: rows per threadgroup is NSG*NR0.
constant short ds4_slots6_pair_nsg [[function_constant(600)]];
// Index 602. OUR slots6 pair only: 1 skips the dequant arithmetic and returns
// GARBAGE, so a test can price the load path against the full kernel. 0 is the
// served path. The same trick the q5_K family used for the same question.
constant bool ds4_slots6_pair_loadonly [[function_constant(602)]];
// Index 603. OUR slots6 pair only: 1 keeps the codebook gathers and the sign
// selects but replaces the four float4 dots with plain adds, so a test can price
// the DOT work separately from the gather/select work. GARBAGE output; timed only.
constant bool ds4_slots6_pair_nodot [[function_constant(603)]];
// Index 604. OUR slots6 sum6 only: 1 reads every global byte and skips the eight
// multiply-accumulate pairs and the dmin fold. GARBAGE output; timed only.
constant bool ds4_slots6_sum6_loadonly [[function_constant(604)]];
// Index 605. OUR slots6 sum6 only: 1 keeps all 32 masked multiply-adds and every
// load, and replaces the SCALE FOLD with a bare sum of the two accumulators, so a
// test can price the scalar tail against the vector body. GARBAGE; timed only.
constant bool ds4_slots6_sum6_nofold [[function_constant(605)]];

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

// TEST-ONLY GEOMETRY CLONE of ds4_laguna_q5_K_matvec_fast_f32 (row 192). The
// body is the served kernel's, copied verbatim; only NSG (simdgroups a
// threadgroup, constant 607) and nr0 (rows a simdgroup, constant 608, <= 8) are
// read from the host. A row's arithmetic does not depend on either -- each row is
// still one simdgroup's lane partials over blocks i = ix, ix+4, ..., then one
// simd_sum -- so every geometry is meant to give the served kernel's bits. Never
// served; the served kernel above is untouched.
constant short ds4_q5k_fast_nsg [[function_constant(607)]];
constant short ds4_q5k_fast_nr0 [[function_constant(608)]];
kernel void ds4_laguna_q5_K_matvec_fast_geom_f32(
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
    const short NSG = ds4_q5k_fast_nsg;
    const short nr0 = ds4_q5k_fast_nr0;
    constexpr int   QK_K = 256;
    const int nb = (int)(in_dim / QK_K);
    const int first_row = (int)((tgpig.x * NSG + sgitg) * nr0);
    if (first_row >= (int)out_dim || tgpig.y >= n_tokens) return;

    device const block_q5_K_ext * x =
        (device const block_q5_K_ext *)(p0 + (uint64_t)first_row * row_bytes);
    // Grouped layout: row0 / rank selects the input slice the row reads.
    const uint group = (uint)first_row / rank;
    device const float * yy = p1 + ((uint64_t)tgpig.y * (uint64_t)(out_dim / rank) + group) * in_dim;

    float sumf[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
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
// CRSI round 6 (row 199): the token-looped twin of ds4_laguna_q5_K_matvec_fast_f32.
// The grid-y token axis re-streams every weight block once per token (0.69x
// GPU at N=4 against four single rows, row 199). Here one threadgroup takes up
// to Q5K_TOK tokens: each block's quants, high bits and scales are loaded into
// registers ONCE and dotted against every token's activations. Per token the
// arithmetic is the single-token kernel's, in the same order and on the same
// lanes, so each token's output is meant to be that kernel's bits; the gate is
// tests/v41_q5k_token_loop.rs. Grid: (groups, ceil(n_tokens / Q5K_TOK), 1).
constant constexpr short Q5K_TOK = 4;
template <bool ROUND>
inline void ds4_q5k_fast_tok_impl(
    device const char* p0, device const float* p1, device float* p2,
    uint in_dim, uint out_dim, uint n_tokens, ulong row_bytes, uint rank,
    uint3 tgpig, uint tiisg, uint sgitg)
{
    constexpr short NSG = 2;
    constexpr short nr0 = 2;
    constexpr int   QK_K = 256;
    const int nb = (int)(in_dim / QK_K);
    const int first_row = (int)((tgpig.x * NSG + sgitg) * nr0);
    const uint t0 = tgpig.y * (uint)Q5K_TOK;
    if (first_row >= (int)out_dim || t0 >= n_tokens) return;
    const short nt = (short)min((uint)Q5K_TOK, n_tokens - t0);

    device const block_q5_K_ext * x =
        (device const block_q5_K_ext *)(p0 + (uint64_t)first_row * row_bytes);
    const uint group = (uint)first_row / rank;
    const uint64_t tok_stride = (uint64_t)(out_dim / rank) * in_dim;
    device const float * yy0 = p1 + ((uint64_t)t0 * (uint64_t)(out_dim / rank) + group) * in_dim;

    float sumf[Q5K_TOK][nr0];
    for (short t = 0; t < Q5K_TOK; ++t) { sumf[t][0] = 0.f; sumf[t][1] = 0.f; }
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

    uint16_t sc16[nr0][4];
    uint8_t qa[nr0][8], qb[nr0][8], qhv[nr0][8];
    half d0[nr0], d1[nr0];

    for (int i = ix; i < nb; i += 4) {
        // The weight, once for all tokens.
        device const uint8_t * q1 = x[i].qs + q_offset;
        device const uint8_t * qh = x[i].qh + l0;
        device const half * dh = &x[i].d;
        device const uint16_t * a = (device const uint16_t *)x[i].scales + iq;
        for (short row = 0; row < nr0; ++row) {
            device const uint8_t * q2 = q1 + 64;
            sc16[row][0] = a[0] & kmask1;
            sc16[row][1] = a[2] & kmask1;
            sc16[row][2] = (uint16_t)(((a[4] >> 0) & kmask2) | ((a[0] & kmask3) >> 2));
            sc16[row][3] = (uint16_t)(((a[4] >> 4) & kmask2) | ((a[2] & kmask3) >> 2));
            for (short l = 0; l < 8; ++l) { qa[row][l] = q1[l]; qb[row][l] = q2[l]; qhv[row][l] = qh[l]; }
            d0[row] = dh[0];
            d1[row] = dh[1];
            q1 += row_bytes;
            qh += row_bytes;
            dh += row_bytes/2;
            a  += row_bytes/2;
        }
        for (short t = 0; t < nt; ++t) {
            device const float * y1 = yy0 + (uint64_t)t * tok_stride + (uint64_t)i * QK_K + y_offset;
            device const float * y2 = y1 + 128;
            float4 sumy = {0.f, 0.f, 0.f, 0.f};
            for (short l = 0; l < 8; ++l) {
                yl[l+0] = y1[l+ 0]; sumy[0] += yl[l+0];
                yl[l+8] = y1[l+32]; sumy[1] += yl[l+8];
                yh[l+0] = y2[l+ 0]; sumy[2] += yh[l+0];
                yh[l+8] = y2[l+32]; sumy[3] += yh[l+8];
            }
            for (short row = 0; row < nr0; ++row) {
                thread const uint8_t * sc8 = (thread const uint8_t *)sc16[row];
                float4 acc1 = {0.f, 0.f, 0.f, 0.f};
                float4 acc2 = {0.f, 0.f, 0.f, 0.f};
                for (short l = 0; l < 8; ++l) {
                    uint8_t h = qhv[row][l];
                    acc1[0] += yl[l+0] * (qa[row][l] & 0x0F);
                    acc1[1] += yl[l+8] * (qa[row][l] & 0xF0);
                    acc1[2] += yh[l+0] * (qb[row][l] & 0x0F);
                    acc1[3] += yh[l+8] * (qb[row][l] & 0xF0);
                    acc2[0] += (h & hm1) ? yl[l+0] : 0.f;
                    acc2[1] += (h & hm2) ? yl[l+8] : 0.f;
                    acc2[2] += (h & hm3) ? yh[l+0] : 0.f;
                    acc2[3] += (h & hm4) ? yh[l+8] : 0.f;
                }
                sumf[t][row] += d0[row] * (sc8[0] * (acc1[0]      + 16.f*acc2[0]) +
                                           sc8[1] * (acc1[1]/16.f + 16.f*acc2[1]) +
                                           sc8[4] * (acc1[2]      + 16.f*acc2[2]) +
                                           sc8[5] * (acc1[3]/16.f + 16.f*acc2[3])) -
                                d1[row] * (sumy[0] * sc8[2] + sumy[1] * sc8[3] +
                                           sumy[2] * sc8[6] + sumy[3] * sc8[7]);
            }
        }
    }

    for (short t = 0; t < nt; ++t) {
        device float * dst_f32 = p2 + (uint64_t)(t0 + t) * out_dim;
        for (short row = 0; row < nr0 && first_row + row < (int)out_dim; ++row) {
            const float tot = simd_sum(sumf[t][row]);
            if (tiisg == 0u) {
                if (ROUND) {
                    uint bits = as_type<uint>(tot);
                    if ((bits & 0x7f800000u) != 0x7f800000u) {
                        bits += 0x7fffu + ((bits >> 16u) & 1u);
                    }
                    dst_f32[first_row + row] = as_type<float>(bits & 0xffff0000u);
                } else {
                    dst_f32[first_row + row] = tot;
                }
            }
        }
    }
}

kernel void ds4_laguna_q5_K_matvec_fast_tok_f32(
    device const  char* p0 [[ buffer(0) ]],
    device const  float* p1 [[ buffer(1) ]],
    device  float* p2 [[ buffer(2) ]],
    constant uint&  in_dim       [[ buffer(3) ]],
    constant uint&  out_dim      [[ buffer(4) ]],
    constant uint&  n_tokens     [[ buffer(5) ]],
    constant ulong& row_bytes    [[ buffer(6) ]],
    constant uint&  rank         [[ buffer(7) ]],
    uint3 tgpig    [[ threadgroup_position_in_grid ]],
    uint tiisg     [[ thread_index_in_simdgroup ]],
    uint sgitg     [[ simdgroup_index_in_threadgroup ]])
{
    ds4_q5k_fast_tok_impl<false>(p0, p1, p2, in_dim, out_dim, n_tokens, row_bytes, rank, tgpig, tiisg, sgitg);
}

kernel void ds4_laguna_q5_K_matvec_fast_tok_r_f32(
    device const  char* p0 [[ buffer(0) ]],
    device const  float* p1 [[ buffer(1) ]],
    device  float* p2 [[ buffer(2) ]],
    constant uint&  in_dim       [[ buffer(3) ]],
    constant uint&  out_dim      [[ buffer(4) ]],
    constant uint&  n_tokens     [[ buffer(5) ]],
    constant ulong& row_bytes    [[ buffer(6) ]],
    constant uint&  rank         [[ buffer(7) ]],
    uint3 tgpig    [[ threadgroup_position_in_grid ]],
    uint tiisg     [[ thread_index_in_simdgroup ]],
    uint sgitg     [[ simdgroup_index_in_threadgroup ]])
{
    ds4_q5k_fast_tok_impl<true>(p0, p1, p2, in_dim, out_dim, n_tokens, row_bytes, rank, tgpig, tiisg, sgitg);
}

// IQ2_XXS sum6, the ours-side counterpart of what the Coder export's IQ2_XXS
// layers run today (antirez's kernel). Same ABI as the emitted IQ2_XS twin:
// p0 weights, p1 expert activations, p2 dst, p3 ids, eight scalars. It loops the
// six slots itself because the ours binding passes no nei0.
//
// Dequant per 32 values, from antirez's kernel (llama.cpp's layout):
//   aux32 = q2[2] | q2[3] << 16;  d = dh * (0.5 + (aux32 >> 28));
//   grid index = aux8[l] (0..255);  sign index = (aux32 >> 7*l) & 127;
//   the grid is pre-multiplied by four, so the sum is scaled by 0.25 once.
kernel void ds4_kernel_mul_mv_id_iq2_xxs_sum6_f32(
    device const  char* p0 [[ buffer(0) ]],
    device const  char* p1 [[ buffer(1) ]],
    device  char* p2 [[ buffer(2) ]],
    device const  char* p3 [[ buffer(3) ]],
    constant uint&  ne00   [[ buffer(4) ]],
    constant uint&  ne0    [[ buffer(5) ]],
    constant uint&  nbi1   [[ buffer(6) ]],
    constant uint&  nb01   [[ buffer(7) ]],
    constant uint&  nb02   [[ buffer(8) ]],
    constant uint&  nb11   [[ buffer(9) ]],
    constant uint&  nb12   [[ buffer(10) ]],
    constant uint&  nb1    [[ buffer(11) ]],
    uint3 tgpig    [[ threadgroup_position_in_grid ]],
    uint tid       [[ thread_index_in_threadgroup ]],
    uint simd_lane [[ thread_index_in_simdgroup ]],
    uint simd_id   [[ simdgroup_index_in_threadgroup ]]
)
{
    constexpr short NW  = 32;
    constexpr short NSG = 2;
    constexpr short NR0 = 4;
    constexpr int QK_K = 256;
    constexpr uint IQ2XXS_BLOCK_BYTES = 66u;

    threadgroup ulong svalues[256];
    threadgroup uchar ssigns[128];

    const ushort tiisg = (ushort)simd_lane;
    const ushort sgitg = (ushort)simd_id;

    {
        const int pos = (32 * (int)sgitg + (int)tiisg) * 4;
        for (int i = 0; i < 4; ++i) svalues[pos + i] = ds4_metal_iq2xxs_grid[pos + i];
        const int pos2 = (32 * (int)sgitg + (int)tiisg) * 2;
        for (int i = 0; i < 2; ++i) ssigns[pos2 + i] = ds4_metal_ksigns_iq2xs[pos2 + i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint token = tgpig.y;
    device const int32_t * token_ids  = (device const int32_t *)(p3 + (uint64_t)token * (uint64_t)nbi1);
    device const char    * token_src1 = p1 + (uint64_t)token * (uint64_t)nb12;

    const int nb   = (int)ne00 / QK_K;
    const int nb32 = nb * (QK_K / 32);
    const int first_row = ((int)tgpig.x * NSG + (int)sgitg) * NR0;
    const int ix = (int)tiisg;

    float sumf[NR0] = { 0.0f, 0.0f, 0.0f, 0.0f };

    for (int expert_slot = 0; expert_slot < 6; ++expert_slot) {
        const int32_t expert = token_ids[expert_slot];
        device const char  * x_base = p0 + (uint64_t)expert * (uint64_t)nb02 + (uint64_t)first_row * (uint64_t)nb01;
        device const float * y      = (device const float *)(token_src1 + (uint64_t)expert_slot * (uint64_t)nb11);
        device const float * y4     = y + 32 * ix;

        float yl[32];
        for (int ib32 = ix; ib32 < nb32; ib32 += 32) {
            for (short i = 0; i < 32; ++i) yl[i] = y4[i];

            const int  ibl = ib32 / (QK_K / 32);
            const int  ib  = ib32 % (QK_K / 32);

            for (short row = 0; row < NR0; ++row) {
                if (first_row + (int)row < (int)ne0) {
                    device const char * rr = x_base + (uint)row * (uint)nb01 + (uint)ibl * IQ2XXS_BLOCK_BYTES;
                    device const uint16_t * q2 = (device const uint16_t *)(rr + 2u) + (uint)(4 * ib);
                    device const half     * dh = (device const half     *)(rr);
                    device const uchar * aux8 = (device const uchar *)q2;
                    const uint32_t aux32 = (uint32_t)q2[2] | ((uint32_t)q2[3] << 16);
                    const float d = (float)dh[0] * (0.5f + (float)(aux32 >> 28));
                    float s = 0.0f;
                    for (short l = 0; l < 4; ++l) {
                        threadgroup const uchar * grid = (threadgroup const uchar *)(svalues + (aux8[l]));
                        const uchar sign = ssigns[(aux32 >> (7 * l)) & 127];
                        for (short j = 0; j < 8; ++j) {
                            s += yl[8 * l + j] * (float)grid[j] *
                                 ((sign & ds4_metal_kmask_iq2xs[j]) ? -1.0f : 1.0f);
                        }
                    }
                    sumf[row] += d * s;
                }
            }
            y4 += 32 * 32;
        }
    }

    device float * dst_f32 = (device float *)(p2 + (uint64_t)token * (uint64_t)nb1);
    for (short row = 0; row < NR0 && first_row + (int)row < (int)ne0; ++row) {
        const float tot = simd_sum(sumf[row]);
        if (tiisg == 0) dst_f32[first_row + (int)row] = tot * 0.25f;
    }
    (void)NW;
    (void)tid;
}

// ─────────────────────────────────────────────────────────────────────────────
// IQ2_XXS pair gate/up matvec with fused SwiGLU and route weight.
//
// `Ours` counterpart of `kernel_mul_mv_id_iq2_xxs_pair_swiglu_f32`, selected by
// DS4_V41_KERNEL_kernel_mul_mv_id_iq2_xxs_pair_swiglu_f32=ours. It must produce
// the same bytes as the bridge shim, which is itself an optimised override of
// upstream moe.metal: shared gate/up input loads, branchless float4 dequant and
// dead-store elimination are ALREADY there. So the win has to come from
// elsewhere, and the served-path price says where:
//
//   0.943 ms/layer for the whole routed MoE (bench v41_served_moe_kernel_timing)
//   => the pair kernel moves ~36.5 MB in ~0.52 ms = ~70 GB/s.
//
// 70 GB/s on resident data is nowhere near the machine's bandwidth, so this
// kernel is NOT bandwidth bound; it is bound by per-block dequant arithmetic and
// by the cost of getting started. At the production geometry
// (gate_groups=288, Z=6, tg 32x2, d_in=5120, NR0=4) there are 276480 blocks over
// 110592 threads = 2.5 blocks per thread. Each threadgroup therefore pays its
// fixed cost -- the 256-entry codebook table load plus a barrier -- to cover
// barely two and a half blocks. Two changes attack exactly that:
//
//   1. (WITHDRAWN.) Widening the threadgroup to NSG=4 was tried and is NOT
//      legal here: the host dispatches MTLSize::new(32, ROUTED_NSG=2, 1), so
//      sgitg never reaches 2 or 3 and the row mapping breaks outright. Any
//      occupancy win has to come from the body, not from the grid shape.
//      Measured: NSG=4/NR0=2 was ~15% faster and produced the WRONG BYTES.
//
//   2. The codebook lookup is restructured so the gather address is computed
//      once per l and reused for both gate and up, and the `y` slice is kept in
//      registers across the row loop instead of being re-read from yl[] for
//      every row.
//
// The arithmetic is deliberately identical to the shim's, term for term: the
// same `dg = d * (0.5 + (aux32>>28))` scale, the same four l-groups of eight
// weights, the same float4 `dot` reduction order, the same `* 0.25f` NSG
// normalisation at the end. That keeps the byte-identity gate reachable.
kernel void ds4_kernel_mul_mv_id_iq2_xxs_pair_swiglu_f32(
    device const  char* p0 [[ buffer(0) ]],
    device const  char* p1 [[ buffer(1) ]],
    device const  char* p2 [[ buffer(2) ]],
    device  char* p3 [[ buffer(3) ]],
    device  char* p4 [[ buffer(4) ]],
    device  char* p5 [[ buffer(5) ]],
    device const  char* p6 [[ buffer(6) ]],
    device const  char* p7 [[ buffer(7) ]],
    constant uint&  ne00   [[ buffer(8) ]],
    constant uint&  ne01   [[ buffer(9) ]],
    constant uint&  ne0    [[ buffer(10) ]],
    constant uint&  ne1    [[ buffer(11) ]],
    constant uint&  ne11   [[ buffer(12) ]],
    constant uint&  nei0   [[ buffer(13) ]],
    constant uint&  nbi1   [[ buffer(14) ]],
    constant uint&  nb01   [[ buffer(15) ]],
    constant uint&  nb02   [[ buffer(16) ]],
    constant uint&  nb11   [[ buffer(17) ]],
    constant uint&  nb12   [[ buffer(18) ]],
    constant uint&  mid_row_stride [[ buffer(19) ]],
    constant uint&  weight_stride  [[ buffer(20) ]],
    constant float& clamp_value    [[ buffer(21) ]],
    uint3 tgpig    [[ threadgroup_position_in_grid ]],
    uint tid       [[ thread_index_in_threadgroup ]],
    uint simd_lane [[ thread_index_in_simdgroup ]],
    uint simd_id   [[ simdgroup_index_in_threadgroup ]]
)
{
    constexpr short NW  = 32;
    // NSG MUST equal the dispatched threadgroup's height: the host encodes this
    // kernel with MTLSize::new(32, ROUTED_NSG, 1) and ROUTED_NSG is 2, so
    // sgitg only ever takes 0 and 1. An earlier draft declared NSG=4 here,
    // which made first_row = (tgpig.x*4 + {0,1})*2 -- covering output rows 0..3
    // and 4..7 was never computed while 2,3,6,7 were computed twice. The row
    // count per threadgroup is NSG*NR0 in both cases, so keeping NR0=4 and
    // restoring NSG=2 reproduces the shim's row assignment exactly.
    constexpr short NSG = 2;
    constexpr short NR0 = 4;
    constexpr int QK_K = 256;

    threadgroup ulong svalues[256];
    threadgroup uchar ssigns[128];

    const ushort tiisg = (ushort)simd_lane;
    const ushort sgitg = (ushort)simd_id;

    {
        const int pos = (32 * (int)sgitg + (int)tiisg) * 4;
        for (int i = 0; i < 4; ++i) svalues[pos + i] = ds4_metal_iq2xxs_grid[pos + i];
        const int pos2 = (32 * (int)sgitg + (int)tiisg) * 2;
        for (int i = 0; i < 2; ++i) ssigns[pos2 + i] = ds4_metal_ksigns_iq2xs[pos2 + i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Expert id for this z; the host dispatches z over the `used` slots.
    const uint iid1 = tgpig.z / nei0;
    const uint idx  = tgpig.z % nei0;
    const int32_t i02 = ((device const int32_t *)(p6 + iid1 * nbi1))[idx];

    const uint i11 = idx % ne11;
    const uint i12 = iid1;

    const uint nb    = ne00 / QK_K;
    const uint nb32  = nb * (QK_K / 32);
    const uint first_row = (tgpig.x * NSG + (uint)sgitg) * NR0;

    // Address in BLOCK units. block_iq2_xxs is 66 bytes (gguf.rs type_size), so
    // advancing a block pointer moves 66 B -- which is what `ibl` below needs.
    // Doing this with a uchar* and nb01 would step a whole 1320-byte row instead.
    device const uchar *xg0 = (device const uchar *)(p0 + (ulong)i02 * nb02 + (ulong)first_row * nb01);
    device const uchar *xu0 = (device const uchar *)(p1 + (ulong)i02 * nb02 + (ulong)first_row * nb01);
    device const float *y  = (device const float *)(p2 + (ulong)i11 * nb11 + (ulong)i12 * nb12);

    float sumg[NR0] = {0.f, 0.f};
    float sumu[NR0] = {0.f, 0.f};

    const float4 bit_lo = float4(0.f, 1.f, 2.f, 3.f);
    const float4 bit_hi = float4(4.f, 5.f, 6.f, 7.f);

    // The shim keeps a `y4` pointer seeded at y + 32*tiisg and advances it by
    // 32*32 per ib32 step: lane tiisg owns the 32 activations at
    // 32*tiisg + 32*32*k. Reloading y[32*tiisg + i] every iteration -- as a
    // first draft did -- reads the SAME 32 elements nb32/32 times, which is a
    // different sum entirely (every element differed, by ~5e-2).
    device const float *y4 = y + 32 * tiisg;

    for (uint ib32 = (uint)tiisg; ib32 < nb32; ib32 += 32) {
        // Keep this block's 32 activations in registers for the whole row loop.
        float yl[32];
        for (short i = 0; i < 32; ++i) yl[i] = y4[i];

        // ib32 counts 32-weight sub-blocks along the row: 8 per 256-block.
        // ibl is the 256-block index (0..nb-1); ib is the sub-block within it.
        const uint ibl = ib32 / (QK_K / 32);
        const uint ib  = ib32 % (QK_K / 32);

        // Two independent offsets: the row base advances by nb01 per output
        // row, and ibl picks the 256-weight block WITHIN the row. An earlier
        // draft folded ibl*66 into a pointer and then bumped that same pointer
        // by nb01 per row, applying the row stride on top of an offset that
        // was already block-relative.
        device const uchar *xgr = xg0 + (ulong)ibl * 66u;
        device const uchar *xur = xu0 + (ulong)ibl * 66u;

        for (short row = 0; row < NR0; ++row) {
            // block_iq2_xxs: { half d; ushort qs[32]; } -- 66 B (see gguf.rs
            // type_size and the 66u constant in the sum6 kernel above).
            const device ushort *qg = (const device ushort *)(xgr + 2) + 4 * ib;
            const device ushort *qu = (const device ushort *)(xur + 2) + 4 * ib;
            const device uchar *aux8g = (const device uchar *)qg;
            const device uchar *aux8u = (const device uchar *)qu;
            const uint aux32g = (uint)qg[2] | ((uint)qg[3] << 16);
            const uint aux32u = (uint)qu[2] | ((uint)qu[3] << 16);
            // Spelled exactly as the shim does: aux32 first, then the integer
            // shift, then the 0.5f promotion. Reassociating this (or splitting
            // the shift across the float cast) perturbs the low bits of the
            // accumulation and costs byte identity.
            const float dg = (float)(*(const device half *)xgr) * (0.5f + (aux32g >> 28));
            const float du = (float)(*(const device half *)xur) * (0.5f + (aux32u >> 28));

            float sg = 0.f;
            float su = 0.f;
            for (short l = 0; l < 4; ++l) {
                // Threadgroup codebook entries addressed by the packed 8-bit
                // index. Both gate and up read the same table slot only if the
                // indices match, which they generally do not, so this stays two
                // gathers -- but each address is now formed once.
                const threadgroup uchar *gridg = (const threadgroup uchar *)(svalues + aux8g[l]);
                const threadgroup uchar *gridu = (const threadgroup uchar *)(svalues + aux8u[l]);
                const uint signg = ssigns[(aux32g >> 7 * l) & 127];
                const uint signu = ssigns[(aux32u >> 7 * l) & 127];

                const float4 v0 = float4(yl[8*l+0], yl[8*l+1], yl[8*l+2], yl[8*l+3]);
                const float4 v1 = float4(yl[8*l+4], yl[8*l+5], yl[8*l+6], yl[8*l+7]);
                const float4 g0 = float4(gridg[0], gridg[1], gridg[2], gridg[3]);
                const float4 g1 = float4(gridg[4], gridg[5], gridg[6], gridg[7]);
                const float4 u0 = float4(gridu[0], gridu[1], gridu[2], gridu[3]);
                const float4 u1 = float4(gridu[4], gridu[5], gridu[6], gridu[7]);

                // Branchless sign from the sign byte's bits, same as the shim.
                const float4 sg0 = select(float4(1.f), float4(-1.f), ((uint4(signg) >> uint4(0u,1u,2u,3u)) & 1u) != 0u);
                const float4 sg1 = select(float4(1.f), float4(-1.f), ((uint4(signg) >> uint4(4u,5u,6u,7u)) & 1u) != 0u);
                const float4 su0 = select(float4(1.f), float4(-1.f), ((uint4(signu) >> uint4(0u,1u,2u,3u)) & 1u) != 0u);
                const float4 su1 = select(float4(1.f), float4(-1.f), ((uint4(signu) >> uint4(4u,5u,6u,7u)) & 1u) != 0u);

                sg += dot(v0 * g0, sg0) + dot(v1 * g1, sg1);
                su += dot(v0 * u0, su0) + dot(v1 * u1, su1);
            }
            // Same order as the shim: the four l-groups fold into sg/su first,
            // then one dg* per row. Not `sumg[row] += dg * dot(...)` per l.
            sumg[row] += dg * sg;
            sumu[row] += du * su;

            // Re-base from xg0 rather than mutating xgr, so the ibl*66 block
            // offset stays row-relative -- what the shim's `xg + ibl` does
            // while its dhg/qg pointers walk ahead by nb01.
            xgr = xg0 + (ulong)ibl * 66u + (ulong)(row + 1) * nb01;
            xur = xu0 + (ulong)ibl * 66u + (ulong)(row + 1) * nb01;
        }
        (void)bit_lo;
        (void)bit_hi;

        y4 += 32 * 32;
    }

    device float *dst_mid_f32 = (device float *)(p5 + (ulong)idx * mid_row_stride);
    device const float *route_w = (device const float *)(p7 + (ulong)idx * weight_stride);
    const float route_weight = route_w[0];
    const float c = clamp_value;

    for (short row = 0; row < NR0; ++row) {
        if ((uint)first_row + (uint)row >= ne0) break;
        const float sum_gate = simd_sum(sumg[row]);
        const float sum_up   = simd_sum(sumu[row]);
        if (tiisg == 0) {
            const uint out_row = first_row + (uint)row;
            // 0.25f is 1/N_R0_IQ2_XXS (four grid entries per 8 weights), the
            // same constant the shim writes -- NOT 1/NSG.
            const float gate = sum_gate * 0.25f;
            const float up   = sum_up   * 0.25f;
            float g = gate;
            float u = up;
            if (c > 1.0e-6f) {
                g = min(g, c);
                u = clamp(u, -c, c);
            }
            const float silu = g / (1.0f + exp(-g));
            dst_mid_f32[out_row] = silu * u * route_weight;
        }
    }
    (void)NW;
    (void)tid;
    (void)p3;
    (void)p4;
}

// ---------------------------------------------------------------------------
// IQ1_S pair_swiglu and sum6.
//
// `MoeExpertQuant::pair_kernel` / `sum6_kernel` name these for GgmlType::IQ1_S
// (v41_bridge.rs:10101 / :10116) and `source_for_available` resolves them to our
// library, because the reference does not define an iq1_s mul_mv_id pair or sum6
// either. They were named but never emitted, so `ours_pipeline` bailed at load:
//     kernel_mul_mv_id_iq1_s_pair_swiglu_f32 is not in our emitted library
// which is what made every served prefill 500.
//
// Both are the iq1_m kernels' structure with the IQ1_S block layout substituted.
// The two differ per `block_iq1_s` vs `block_iq1_m` (glm5_stream.rs:958 / :993):
//
//   IQ1_S (50 B, gguf.rs:224): d(half) 0..2 | qs[32] 2..34 | qh[8xu16] 34..50
//     per ib: dl = d*(2*((qh[ib]>>12)&7)+1); delta sign is bit 15;
//             grid index = qs[4*ib+l] | (((qh[ib]>>3l)&7)<<8)
//
//   IQ1_M (56 B, gguf.rs:232): qs[32] 0..32 | qh[16] 32..48 | scales[4xu16] 48..56
//     per ib: dl from the scales array; the high qh bits are the grid's top 3.
//
// So IQ1_S carries its sub-scale AND its delta sign inside the same u16 that
// IQ1_M splits across two arrays, and there are eight such u16s, not four.
// The arithmetic below is otherwise identical, including the iq1s grid (both
// types index ds4_metal_iq1s_grid_gpu) and the (delta - 1) fold that turns the
// grid's 0..15 nibbles into the signed (-1,1)+step values.
// ---------------------------------------------------------------------------

kernel void ds4_kernel_mul_mv_id_iq1_s_sum6_f32(
    device const  char* p0 [[ buffer(0) ]],
    device const  char* p1 [[ buffer(1) ]],
    device  char* p2 [[ buffer(2) ]],
    device const  char* p3 [[ buffer(3) ]],
    constant uint&  ne00   [[ buffer(4) ]],
    constant uint&  ne0    [[ buffer(5) ]],
    constant uint&  nbi1   [[ buffer(6) ]],
    constant uint&  nb01   [[ buffer(7) ]],
    constant uint&  nb02   [[ buffer(8) ]],
    constant uint&  nb11   [[ buffer(9) ]],
    constant uint&  nb12   [[ buffer(10) ]],
    constant uint&  nb1    [[ buffer(11) ]],
    uint3 tgpig    [[ threadgroup_position_in_grid ]],
    uint tid       [[ thread_index_in_threadgroup ]],
    uint simd_lane [[ thread_index_in_simdgroup ]],
    uint simd_id   [[ simdgroup_index_in_threadgroup ]]
)
{
    constexpr short NW   = 32;
    constexpr short NSG  = 2;
    constexpr short NR0  = 4;
    constexpr int   QK_K = 256;
    constexpr uint  IQ1S_BLOCK_BYTES = 50u;   // d(2) qs[32](2..34) qh[8xu16](34..50)

    const ushort tiisg = (ushort)simd_lane;
    const ushort sgitg = (ushort)simd_id;

    const uint token = tgpig.y;
    device const int32_t * token_ids  = (device const int32_t *)(p3 + (uint64_t)token * (uint64_t)nbi1);
    device const char    * token_src1 = p1 + (uint64_t)token * (uint64_t)nb12;

    const int nb   = (int)ne00 / QK_K;
    const int nb32 = nb * (QK_K / 32);
    const int r0 = (int)tgpig.x;
    const int first_row = (r0 * NSG + (int)sgitg) * NR0;
    const int ix = (int)tiisg;

    float sumf[NR0] = { 0.0f, 0.0f, 0.0f, 0.0f };

    for (int expert_slot = 0; expert_slot < 6; ++expert_slot) {
        const int32_t expert = token_ids[expert_slot];

        device const char  * x_base = p0 + (uint64_t)expert * (uint64_t)nb02 + (uint64_t)first_row * (uint64_t)nb01;
        device const float * y      = (device const float *)(token_src1 + (uint64_t)expert_slot * (uint64_t)nb11);
        device const float * y4     = y + 32 * ix;

        float yl[32];
        for (int ib32 = ix; ib32 < nb32; ib32 += 32) {
            for (short i = 0; i < 32; ++i) {
                yl[i] = y4[i];
            }

            const int  ibl = ib32 / (QK_K / 32);
            const int  ib  = ib32 % (QK_K / 32);
            const uint blk = (uint)ibl * IQ1S_BLOCK_BYTES;
            const uint qh_off = 34u + 2u * (uint)ib;

            for (short row = 0; row < NR0; ++row) {
                if (first_row + (int)row >= (int)ne0) continue;
                device const char * rr = x_base + (uint)row * (uint)nb01 + blk;

                const ushort hb = *(device const ushort *)(rr);
                const float d = (float)as_type<half>(hb);

                // IQ1_S keeps sub-scale and sign in this one u16.
                const ushort qh = *(device const ushort *)(rr + qh_off);
                const float dl = d * (float)(2 * ((qh >> 12) & 7) + 1);
                const float delta = (qh & 0x8000) ? -ds4_metal_iq1s_delta : ds4_metal_iq1s_delta;

                device const uchar * qs = (device const uchar *)(rr) + 2;
                // Four grids per 32-weight chunk; the top 3 index bits come from
                // this ib's own qh, three bits at a time.
                device const uchar * q = qs + 4 * ib;
                constant uchar * g1 = (constant uchar *)(ds4_metal_iq1s_grid_gpu + (q[0] | (((qh >>  0) & 7) << 8)));
                constant uchar * g2 = (constant uchar *)(ds4_metal_iq1s_grid_gpu + (q[1] | (((qh >>  3) & 7) << 8)));
                constant uchar * g3 = (constant uchar *)(ds4_metal_iq1s_grid_gpu + (q[2] | (((qh >>  6) & 7) << 8)));
                constant uchar * g4 = (constant uchar *)(ds4_metal_iq1s_grid_gpu + (q[3] | (((qh >>  9) & 7) << 8)));

                float s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f;
                float y1 = 0.0f, y2 = 0.0f, y3 = 0.0f, y4v = 0.0f;
                for (short j = 0; j < 4; ++j) {
                    s1 += yl[j] * (g1[j] & 0xf) + yl[j + 4] * (g1[j] >> 4);
                    s2 += yl[j + 8] * (g2[j] & 0xf) + yl[j + 12] * (g2[j] >> 4);
                    s3 += yl[j + 16] * (g3[j] & 0xf) + yl[j + 20] * (g3[j] >> 4);
                    s4 += yl[j + 24] * (g4[j] & 0xf) + yl[j + 28] * (g4[j] >> 4);
                }
                for (short j = 0; j < 8; ++j) {
                    y1 += yl[j];
                    y2 += yl[j + 8];
                    y3 += yl[j + 16];
                    y4v += yl[j + 24];
                }

                sumf[row] += dl * (s1 + (delta - 1.0f) * y1)
                           + dl * (s2 + (delta - 1.0f) * y2)
                           + dl * (s3 + (delta - 1.0f) * y3)
                           + dl * (s4 + (delta - 1.0f) * y4v);
            }

            y4 += 32 * 32;
        }
    }

    device float * dst_f32 = (device float *)(p2 + (uint64_t)token * (uint64_t)nb1);

    for (short row = 0; row < NR0 && first_row + (int)row < (int)ne0; ++row) {
        const float tot = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + (int)row] = tot;
        }
    }
    (void)NW;
    (void)tid;
}

kernel void ds4_kernel_mul_mv_id_iq1_s_pair_swiglu_f32(
    device const  char* p0 [[ buffer(0) ]],
    device const  char* p1 [[ buffer(1) ]],
    device const  char* p2 [[ buffer(2) ]],
    device  char* p3 [[ buffer(3) ]],
    device  char* p4 [[ buffer(4) ]],
    device  char* p5 [[ buffer(5) ]],
    device const  char* p6 [[ buffer(6) ]],
    device const  char* p7 [[ buffer(7) ]],
    constant uint&  ne00            [[ buffer(8) ]],
    constant uint&  ne01            [[ buffer(9) ]],
    constant uint&  ne0             [[ buffer(10) ]],
    constant uint&  ne1             [[ buffer(11) ]],
    constant uint&  ne11            [[ buffer(12) ]],
    constant uint&  nei0            [[ buffer(13) ]],
    constant uint&  nbi1            [[ buffer(14) ]],
    constant uint&  nb01            [[ buffer(15) ]],
    constant uint&  nb02            [[ buffer(16) ]],
    constant uint&  nb11            [[ buffer(17) ]],
    constant uint&  nb12            [[ buffer(18) ]],
    constant uint&  mid_row_stride  [[ buffer(19) ]],
    constant uint&  weight_stride   [[ buffer(20) ]],
    constant float& clamp_value     [[ buffer(21) ]],
    uint3 tgpig    [[ threadgroup_position_in_grid ]],
    uint tid       [[ thread_index_in_threadgroup ]],
    uint simd_lane [[ thread_index_in_simdgroup ]],
    uint simd_id   [[ simdgroup_index_in_threadgroup ]]
)
{
    constexpr short NW   = 32;
    constexpr short NSG  = 2;
    constexpr short NR0  = 4;
    constexpr int   QK_K = 256;
    constexpr uint  IQ1S_BLOCK_BYTES = 50u;

    const ushort tiisg = (ushort)simd_lane;
    const ushort sgitg = (ushort)simd_id;

    const uint iid1 = tgpig.z / nei0;
    const uint idx  = tgpig.z % nei0;

    device const int32_t * ids_row = (device const int32_t *)(p6 + (uint64_t)iid1 * (uint64_t)nbi1);
    const int32_t i02 = ids_row[idx];

    const uint i11 = idx % ne11;
    const uint i12 = iid1;

    device const char * src0_gate_cur = p0 + (uint64_t)i02 * (uint64_t)nb02;
    device const char * src0_up_cur   = p1 + (uint64_t)i02 * (uint64_t)nb02;
    device const char * src1_cur      = p2 + (uint64_t)i11 * (uint64_t)nb11 + (uint64_t)i12 * (uint64_t)nb12;

    const int nb = (int)ne00 / QK_K;
    const int r0 = (int)tgpig.x;
    const int first_row = (r0 * NSG + (int)sgitg) * NR0;

    device const char  * xg_base = src0_gate_cur + (uint64_t)first_row * (uint64_t)nb01;
    device const char  * xu_base = src0_up_cur   + (uint64_t)first_row * (uint64_t)nb01;
    device const float * y       = (device const float *)src1_cur;

    const int ix = (int)tiisg;
    device const float * y4 = y + 32 * ix;

    float yl[32];
    float sumg[NR0] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float sumu[NR0] = { 0.0f, 0.0f, 0.0f, 0.0f };

    const int nb32 = nb * (QK_K / 32);

    for (int ib32 = ix; ib32 < nb32; ib32 += 32) {
        for (short i = 0; i < 32; ++i) {
            yl[i] = y4[i];
        }

        const int  ibl = ib32 / (QK_K / 32);
        const int  ib  = ib32 % (QK_K / 32);
        const uint blk = (uint)ibl * IQ1S_BLOCK_BYTES;
        const uint qh_off = 34u + 2u * (uint)ib;

        for (short row = 0; row < NR0; ++row) {
            device const char * rg = xg_base + (uint)row * (uint)nb01 + blk;
            device const char * ru = xu_base + (uint)row * (uint)nb01 + blk;

            const float dg = (float)as_type<half>(*(device const ushort *)(rg));
            const float du = (float)as_type<half>(*(device const ushort *)(ru));

            const ushort qhg = *(device const ushort *)(rg + qh_off);
            const ushort qhu = *(device const ushort *)(ru + qh_off);

            const float dlg = dg * (float)(2 * ((qhg >> 12) & 7) + 1);
            const float dlu = du * (float)(2 * ((qhu >> 12) & 7) + 1);
            const float deltag = (qhg & 0x8000) ? -ds4_metal_iq1s_delta : ds4_metal_iq1s_delta;
            const float deltau = (qhu & 0x8000) ? -ds4_metal_iq1s_delta : ds4_metal_iq1s_delta;

            device const uchar * qsg = (device const uchar *)(rg) + 2 + 4 * ib;
            device const uchar * qsu = (device const uchar *)(ru) + 2 + 4 * ib;

            constant uchar * gg1 = (constant uchar *)(ds4_metal_iq1s_grid_gpu + (qsg[0] | (((qhg >> 0) & 7) << 8)));
            constant uchar * gg2 = (constant uchar *)(ds4_metal_iq1s_grid_gpu + (qsg[1] | (((qhg >> 3) & 7) << 8)));
            constant uchar * gg3 = (constant uchar *)(ds4_metal_iq1s_grid_gpu + (qsg[2] | (((qhg >> 6) & 7) << 8)));
            constant uchar * gg4 = (constant uchar *)(ds4_metal_iq1s_grid_gpu + (qsg[3] | (((qhg >> 9) & 7) << 8)));
            constant uchar * gu1 = (constant uchar *)(ds4_metal_iq1s_grid_gpu + (qsu[0] | (((qhu >> 0) & 7) << 8)));
            constant uchar * gu2 = (constant uchar *)(ds4_metal_iq1s_grid_gpu + (qsu[1] | (((qhu >> 3) & 7) << 8)));
            constant uchar * gu3 = (constant uchar *)(ds4_metal_iq1s_grid_gpu + (qsu[2] | (((qhu >> 6) & 7) << 8)));
            constant uchar * gu4 = (constant uchar *)(ds4_metal_iq1s_grid_gpu + (qsu[3] | (((qhu >> 9) & 7) << 8)));

            float sg1 = 0.0f, sg2 = 0.0f, sg3 = 0.0f, sg4 = 0.0f;
            float su1 = 0.0f, su2 = 0.0f, su3 = 0.0f, su4 = 0.0f;
            float yg1 = 0.0f, yg2 = 0.0f, yg3 = 0.0f, yg4 = 0.0f;
            for (short j = 0; j < 4; ++j) {
                sg1 += yl[j] * (gg1[j] & 0xf) + yl[j + 4] * (gg1[j] >> 4);
                sg2 += yl[j + 8] * (gg2[j] & 0xf) + yl[j + 12] * (gg2[j] >> 4);
                sg3 += yl[j + 16] * (gg3[j] & 0xf) + yl[j + 20] * (gg3[j] >> 4);
                sg4 += yl[j + 24] * (gg4[j] & 0xf) + yl[j + 28] * (gg4[j] >> 4);
                su1 += yl[j] * (gu1[j] & 0xf) + yl[j + 4] * (gu1[j] >> 4);
                su2 += yl[j + 8] * (gu2[j] & 0xf) + yl[j + 12] * (gu2[j] >> 4);
                su3 += yl[j + 16] * (gu3[j] & 0xf) + yl[j + 20] * (gu3[j] >> 4);
                su4 += yl[j + 24] * (gu4[j] & 0xf) + yl[j + 28] * (gu4[j] >> 4);
            }
            for (short j = 0; j < 8; ++j) {
                yg1 += yl[j];
                yg2 += yl[j + 8];
                yg3 += yl[j + 16];
                yg4 += yl[j + 24];
            }

            sumg[row] += dlg * (sg1 + (deltag - 1.0f) * yg1)
                       + dlg * (sg2 + (deltag - 1.0f) * yg2)
                       + dlg * (sg3 + (deltag - 1.0f) * yg3)
                       + dlg * (sg4 + (deltag - 1.0f) * yg4);
            sumu[row] += dlu * (su1 + (deltau - 1.0f) * yg1)
                       + dlu * (su2 + (deltau - 1.0f) * yg2)
                       + dlu * (su3 + (deltau - 1.0f) * yg3)
                       + dlu * (su4 + (deltau - 1.0f) * yg4);
        }

        y4 += 32 * 32;
    }

    device float * dst_gate_f32 = (device float *)(p3 + ((uint64_t)i12 * (uint64_t)ne1 * (uint64_t)ne0 + (uint64_t)i11 * (uint64_t)ne0) * 4u);
    device float * dst_up_f32   = (device float *)(p4 + ((uint64_t)i12 * (uint64_t)ne1 * (uint64_t)ne0 + (uint64_t)i11 * (uint64_t)ne0) * 4u);
    device float * dst_mid_f32  = (device float *)(p5 + (uint64_t)idx * (uint64_t)mid_row_stride);
    device const float * route_w = (device const float *)(p7 + (uint64_t)idx * (uint64_t)weight_stride);

    const float c = clamp_value;
    const float route_weight = route_w[0];
    for (short row = 0; row < NR0 && first_row + (int)row < (int)ne0; ++row) {
        const float sum_gate = simd_sum(sumg[row]);
        const float sum_up   = simd_sum(sumu[row]);
        if (tiisg == 0) {
            const int out_row = first_row + (int)row;
            const float gate = sum_gate;
            const float up   = sum_up;
            float g = gate;
            float u = up;
            if (c > 1.0e-6f) {
                g = fmin(g, c);
                u = clamp(u, -c, c);
            }
            dst_gate_f32[out_row] = gate;
            dst_up_f32  [out_row] = up;
            const float silu = g / (1.0f + exp(-g));
            dst_mid_f32 [out_row] = silu * u * route_weight;
        }
    }
    (void)NW;
    (void)tid;
    (void)ne01;
}

// ─────────────────────────────────────────────────────────────────────────────
// IQ2_XXS pair gate/up matvec, RESIDENT-SLOT bindings, fused SwiGLU + route weight.
//
// `Ours` counterpart of `kernel_mul_mv_slots6_iq2_xxs_pair_swiglu_f32`. The
// served routed MoE binds six experts as six (buffer, offset) pairs and indexes
// them on `tgpig.z`, which is a different binding convention from the `_id_`
// family -- that one hands over ONE tensor plus an id array and addresses the
// expert as `id * nb02`. Row 160 measured the consequence: the served path runs
// upstream's `slots6` kernels and there is no `ds4_` implementation of them, so
// there was nothing to A/B against and no lever to move.
//
// The DEQUANT BODY IS THE `_id_` KERNEL'S, term for term: the same threadgroup
// codebook load, the same four l-groups of eight weights per 32-weight sub-block,
// the same float4 dot order, the same `* 0.25f`, the same clamp-then-SiLU. Only
// the ADDRESSING changes -- the expert base is the bound pointer itself instead
// of an id-scaled offset into a shared tensor -- which is what keeps the
// byte-identity gate reachable against upstream.
//
// Argument order and buffer indices match what `encode_routed_moe_n` binds, and
// match upstream's declaration order exactly, because the host sets those
// indices: args 0, act 1, gate 2..7, up 8..13, x 14, gate_out 15, up_out 16,
// mid 17, weights 18. `dst_gate` and `dst_up` are bound but unused here; the
// fused kernel writes only `mid`, exactly as upstream's does.

struct ds4_ext_args_mul_mv_id {
    int32_t  nei0;
    int32_t  nei1;
    uint64_t nbi1;
    int32_t  ne00;
    int32_t  ne01;
    int32_t  ne02;
    uint64_t nb00;
    uint64_t nb01;
    uint64_t nb02;
    int32_t  ne10;
    int32_t  ne11;
    int32_t  ne12;
    int32_t  ne13;
    uint64_t nb10;
    uint64_t nb11;
    uint64_t nb12;
    int32_t  ne0;
    int32_t  ne1;
    uint64_t nb1;
    int32_t  nr0;
    int32_t  tp_rank;
    int32_t  tp_world;
    int32_t  tp_addend;
    int32_t  tp_expert_base;
};

struct ds4_ext_moe_swiglu_weight_args {
    uint32_t width;
    uint32_t rows;
    uint64_t gate_row_stride;
    uint64_t up_row_stride;
    uint64_t mid_row_stride;
    uint64_t weight_stride;
    uint32_t write_clamped;
    float    clamp_value;
};

kernel void ds4_kernel_mul_mv_slots6_iq2_xxs_pair_swiglu_f32(
        constant ds4_ext_args_mul_mv_id & args,
        constant ds4_ext_moe_swiglu_weight_args & act,
        device const char * src0_gate0,
        device const char * src0_gate1,
        device const char * src0_gate2,
        device const char * src0_gate3,
        device const char * src0_gate4,
        device const char * src0_gate5,
        device const char * src0_up0,
        device const char * src0_up1,
        device const char * src0_up2,
        device const char * src0_up3,
        device const char * src0_up4,
        device const char * src0_up5,
        device const float * src1,
        device       char * dst_gate,
        device       char * dst_up,
        device       char * dst_mid,
        device const float * weights,
        uint3  tgpig[[threadgroup_position_in_grid]],
        uint   tiitg[[thread_index_in_threadgroup]],
        uint   tiisg[[thread_index_in_simdgroup]],
        uint   sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG  = ds4_slots6_pair_nsg;
    // NR0 is a FUNCTION CONSTANT (index 601), not a constexpr, so the host can
    // price 4 rows a simdgroup against 8 from ONE binary. The lever is the rows
    // per THREADGROUP (NSG * NR0 = 8 or 16): the 256-entry codebook load and the
    // barrier are paid once per threadgroup, so 16 rows halves both per row.
    // Arrays are sized for the maximum the host allows (see set_slots6_pair_nr0).
    const short NR0 = ds4_slots6_pair_nr0;
    constexpr short NR0_MAX = 8;
    constexpr int   QK_K = 256;

    // z carries the (token, slot) product exactly as upstream's does: the token
    // is `z / nei0` and the slot `z % nei0`, so slot ids stay token-major.
    const int iid1 = (int)(tgpig.z / (uint)args.nei0);
    const int idx  = (int)(tgpig.z % (uint)args.nei0);

    // The expert base is the BOUND POINTER. This switch is the only structural
    // difference from the `_id_` kernel, which computes `id * nb02` instead.
    device const char *gate_cur = src0_gate0;
    device const char *up_cur   = src0_up0;
    switch (idx) {
    case 1: gate_cur = src0_gate1; up_cur = src0_up1; break;
    case 2: gate_cur = src0_gate2; up_cur = src0_up2; break;
    case 3: gate_cur = src0_gate3; up_cur = src0_up3; break;
    case 4: gate_cur = src0_gate4; up_cur = src0_up4; break;
    case 5: gate_cur = src0_gate5; up_cur = src0_up5; break;
    default: break;
    }

    const int i11 = idx % args.ne11;
    const int i12 = iid1;

    threadgroup ulong svalues[256];
    threadgroup uchar ssigns[128];
    {
        // BOUNDED LOADS. The tables are 256 entries and 128 bytes; at NSG=2 the
        // 64 threads cover them exactly, but a wider threadgroup would write past
        // both arrays. Guard rather than grow the table: the first 64 threads
        // already load every entry. The BARRIER stays unconditional -- every
        // thread must reach it.
        const int pos = (32 * (int)sgitg + (int)tiisg) * 4;
        if (pos < 256) {
            for (int i = 0; i < 4; ++i) svalues[pos + i] = ds4_metal_iq2xxs_grid[pos + i];
        }
        const int pos2 = (32 * (int)sgitg + (int)tiisg) * 2;
        if (pos2 < 128) {
            for (int i = 0; i < 2; ++i) ssigns[pos2 + i] = ds4_metal_ksigns_iq2xs[pos2 + i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint ne00 = (uint)args.ne00;
    const uint nb   = ne00 / QK_K;
    const uint nb32 = nb * (QK_K / 32);
    const uint first_row = (tgpig.x * NSG + sgitg) * NR0;

    device const uchar *xg0 = (device const uchar *)(gate_cur + (ulong)first_row * args.nb01);
    device const uchar *xu0 = (device const uchar *)(up_cur   + (ulong)first_row * args.nb01);
    device const float *y   = (device const float *)(src1 + (ulong)i11 * args.nb11 + (ulong)i12 * args.nb12);

    float sumg[NR0_MAX] = {0.f};
    float sumu[NR0_MAX] = {0.f};

    device const float *y4 = y + 32 * tiisg;

    for (uint ib32 = (uint)tiisg; ib32 < nb32; ib32 += 32) {
        float yl[32];
        for (short i = 0; i < 32; ++i) yl[i] = y4[i];

        const uint ibl = ib32 / (QK_K / 32);
        const uint ib  = ib32 % (QK_K / 32);

        device const uchar *xgr = xg0 + (ulong)ibl * 66u;
        device const uchar *xur = xu0 + (ulong)ibl * 66u;

        for (short row = 0; row < NR0; ++row) {
            const device ushort *qg = (const device ushort *)(xgr + 2) + 4 * ib;
            const device ushort *qu = (const device ushort *)(xur + 2) + 4 * ib;
            const device uchar *aux8g = (const device uchar *)qg;
            const device uchar *aux8u = (const device uchar *)qu;
            const uint aux32g = (uint)qg[2] | ((uint)qg[3] << 16);
            const uint aux32u = (uint)qu[2] | ((uint)qu[3] << 16);
            const float dg = (float)(*(const device half *)xgr) * (0.5f + (aux32g >> 28));
            const float du = (float)(*(const device half *)xur) * (0.5f + (aux32u >> 28));

            float sg = 0.f;
            float su = 0.f;
            if (ds4_slots6_pair_loadonly) {
                // LOAD-ONLY DIAGNOSTIC. Every GLOBAL byte the full kernel reads is
                // still read: this row's qg/qu words, both half scales, and the y
                // slice (in registers). They are folded into sg/su so the compiler
                // cannot delete the loads. The four l-groups -- codebook gathers,
                // sign selects and float4 dots -- are skipped. Output is GARBAGE by
                // design; this arm is timed, never compared.
                sg = (float)((uint)aux8g[0] + (uint)aux8u[0] + (aux32g & 0xffu));
                su = (float)((uint)aux8g[3] + (uint)aux8u[3] + (aux32u & 0xffu));
                sg += yl[0] + yl[31];
            } else {
            for (short l = 0; l < 4; ++l) {
                const threadgroup uchar *gridg = (const threadgroup uchar *)(svalues + aux8g[l]);
                const threadgroup uchar *gridu = (const threadgroup uchar *)(svalues + aux8u[l]);
                const uint signg = ssigns[(aux32g >> 7 * l) & 127];
                const uint signu = ssigns[(aux32u >> 7 * l) & 127];

                const float4 v0 = float4(yl[8*l+0], yl[8*l+1], yl[8*l+2], yl[8*l+3]);
                const float4 v1 = float4(yl[8*l+4], yl[8*l+5], yl[8*l+6], yl[8*l+7]);
                const float4 g0 = float4(gridg[0], gridg[1], gridg[2], gridg[3]);
                const float4 g1 = float4(gridg[4], gridg[5], gridg[6], gridg[7]);
                const float4 u0 = float4(gridu[0], gridu[1], gridu[2], gridu[3]);
                const float4 u1 = float4(gridu[4], gridu[5], gridu[6], gridu[7]);

                const float4 sg0 = select(float4(1.f), float4(-1.f), ((uint4(signg) >> uint4(0u,1u,2u,3u)) & 1u) != 0u);
                const float4 sg1 = select(float4(1.f), float4(-1.f), ((uint4(signg) >> uint4(4u,5u,6u,7u)) & 1u) != 0u);
                const float4 su0 = select(float4(1.f), float4(-1.f), ((uint4(signu) >> uint4(0u,1u,2u,3u)) & 1u) != 0u);
                const float4 su1 = select(float4(1.f), float4(-1.f), ((uint4(signu) >> uint4(4u,5u,6u,7u)) & 1u) != 0u);

                if (ds4_slots6_pair_nodot) {
                    // NO-DOT DIAGNOSTIC (603). Consume ONE lane of each gathered
                    // float4 with an add. The first version summed all four lanes
                    // and measured SLOWER than the full kernel (0.359 vs 0.281 ms):
                    // 32 scalar adds per l are not cheaper than the four dots they
                    // replaced, so that arm removed nothing. One add per vector
                    // keeps the 8-byte loads live; the compiler may narrow the
                    // four-lane sign select to the consumed lane, which is the
                    // caveat on what this arm prices.
                    sg += g0.x + g1.x + sg0.x + sg1.x;
                    su += u0.x + u1.x + su0.x + su1.x;
                } else {
                    sg += dot(v0 * g0, sg0) + dot(v1 * g1, sg1);
                    su += dot(v0 * u0, su0) + dot(v1 * u1, su1);
                }
            }
            }
            sumg[row] += dg * sg;
            sumu[row] += du * su;

            xgr = xg0 + (ulong)ibl * 66u + (ulong)(row + 1) * args.nb01;
            xur = xu0 + (ulong)ibl * 66u + (ulong)(row + 1) * args.nb01;
        }
        y4 += 32 * 32;
    }

    device float *dst_mid_f32 = (device float *)(dst_mid + (ulong)idx * act.mid_row_stride);
    device const float *route_w = (device const float *)((device const char *)weights + (ulong)idx * act.weight_stride);
    const float route_weight = route_w[0];
    const float c = act.clamp_value;

    for (short row = 0; row < NR0; ++row) {
        if (first_row + (uint)row >= (uint)args.ne0) break;
        const float sum_gate = simd_sum(sumg[row]);
        const float sum_up   = simd_sum(sumu[row]);
        if (tiisg == 0) {
            const uint out_row = first_row + (uint)row;
            const float gate = sum_gate * 0.25f;
            const float up   = sum_up   * 0.25f;
            float g = gate;
            float u = up;
            if (c > 1.0e-6f) {
                g = min(g, c);
                u = clamp(u, -c, c);
            }
            const float silu = g / (1.0f + exp(-g));
            dst_mid_f32[out_row] = silu * u * route_weight;
        }
    }
    (void)dst_gate;
    (void)dst_up;
    (void)tiitg;
}

// ---------------------------------------------------------------------------
// slots6 Q2_K sum6 — the `Ours` counterpart of
// `kernel_mul_mv_slots6_q2_K_sum6_f32`. Row 160 established that the served
// routed MoE runs upstream's slots6 pair AND sum6 with no `ds4_` implementation
// of either; row 161 wrote the pair half, and this is the other half.
//
// The dequant body is upstream's, term for term: the same `sc`/`qs`/`dh` byte
// addressing off `nb01`, the same two `float4` accumulators, the same
// `1/256`, `1/4`, `1/16`, `1/64` fold and the `dmin` subtraction with
// `sumy`. Only the ADDRESSING of the expert changes: the base is the bound
// pointer for slot `expert_slot`, not `src0N` picked by a switch — the two are
// the same thing written differently, and keeping the arithmetic byte-equal is
// what lets the identity gate be reachable.
//
// There is NO threadgroup memory: the Q2_K sum needs no codebook, which is why
// the host binds none for it.
// The Q2_K block, declared here because `block_q2_K` is upstream's and this
// file compiles in the same library as it. Field order and strides are the
// layout `gguf.rs` sizes at 84 bytes: scales[16] | qs[64] | d | dmin.
struct block_q2_K_ext {
    uchar scales[256/16];
    uchar qs[256/4];
    half d;
    half dmin;
};

kernel void ds4_kernel_mul_mv_slots6_q2_K_sum6_f32(
        constant ds4_ext_args_mul_mv_id & args,
        device const char * src00,
        device const char * src01,
        device const char * src02,
        device const char * src03,
        device const char * src04,
        device const char * src05,
        device const float * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        uint   tiisg[[thread_index_in_simdgroup]],
        uint   sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr int   QK_K = 256;
    constexpr short NR0  = 4;
    const short NSG = ds4_slots6_pair_nsg;

    const int nb = (int)args.ne00 / QK_K;
    const int first_row = ((int)tgpig.x * NSG + (int)sgitg) * NR0;
    const uint token = tgpig.y;
    // BYTE ARITHMETIC, not float arithmetic. `nb11`, `nb12` and `nb1` are byte
    // strides, so adding them to a `float *` scales the offset by 4. The first
    // version declared the activations as `device const float *` and did exactly
    // that: experts 1..5 then read from four times the intended offset and 189
    // of 5120 output lanes differed from upstream by 8-40x. Upstream keeps a
    // `char *` base for this reason.
    device const char *token_src1 = (device const char *)src1 + (ulong)token * args.nb12;

    float sumf[NR0] = {0.f, 0.f, 0.f, 0.f};

    const short ix = (short)tiisg / 8;
    const short it = (short)tiisg % 8;
    const short iq = it / 4;
    const short ir = it % 4;
    const short is = (8 * ir) / 16;

    // A SWITCH, not a local array of device pointers. The first draft held the
    // six bases in `device const char *slots[6]` indexed by the loop variable;
    // that was NOT the defect that produced 189 differing lanes (a byte-offset
    // bug below was), but the switch is what upstream does and it costs nothing.
    for (int expert_slot = 0; expert_slot < 6; ++expert_slot) {
        device const char *src0_cur = src00;
        switch (expert_slot) {
        case 1: src0_cur = src01; break;
        case 2: src0_cur = src02; break;
        case 3: src0_cur = src03; break;
        case 4: src0_cur = src04; break;
        case 5: src0_cur = src05; break;
        default: break;
        }
        device const block_q2_K_ext *x =
            (device const block_q2_K_ext *)(src0_cur + (ulong)first_row * args.nb01);
        device const float *y = (device const float *)(token_src1 + (ulong)expert_slot * args.nb11);
        device const float *y4 = y + ix * QK_K + 128 * iq + 8 * ir;

        for (int ib = ix; ib < nb; ib += 4) {
            float yl[32];
            float4 sumy = {0.f, 0.f, 0.f, 0.f};
            for (short i = 0; i < 8; ++i) {
                yl[i +  0] = y4[i +  0]; sumy[0] += yl[i +  0];
                yl[i +  8] = y4[i + 32]; sumy[1] += yl[i +  8];
                yl[i + 16] = y4[i + 64]; sumy[2] += yl[i + 16];
                yl[i + 24] = y4[i + 96]; sumy[3] += yl[i + 24];
            }

            device const uchar  *sc = (device const uchar  *)x[ib].scales + 8 * iq + is;
            device const ushort *qs = (device const ushort *)x[ib].qs + 16 * iq + 4 * ir;
            device const half   *dh = &x[ib].d;

            for (short row = 0; row < NR0; ++row) {
                if (first_row + row < args.ne0) {
                    if (ds4_slots6_sum6_loadonly) {
                        // LOAD-ONLY DIAGNOSTIC (constant 604). Every global byte
                        // the full kernel reads is still read -- this row's
                        // scales, its qs words, and dh -- and each is folded into
                        // the accumulator with adds so the compiler cannot drop
                        // the loads. The eight multiply-accumulate pairs and the
                        // `dmin` fold are skipped. Output is GARBAGE by design;
                        // this arm is timed, never compared.
                        sumf[row] += (float)((sc[0] & 0xF) + (sc[6] & 0xF0))
                                   + (float)(qs[0] & 0x0003) + (float)(qs[7] & 0xc000)
                                   + (float)dh[0] + (float)dh[1];
                    } else {
                    float4 acc1 = {0.f, 0.f, 0.f, 0.f};
                    float4 acc2 = {0.f, 0.f, 0.f, 0.f};
                    for (int i = 0; i < 8; i += 2) {
                        acc1[0] += yl[i +  0] * (qs[i / 2] & 0x0003);
                        acc2[0] += yl[i +  1] * (qs[i / 2] & 0x0300);
                        acc1[1] += yl[i +  8] * (qs[i / 2] & 0x000c);
                        acc2[1] += yl[i +  9] * (qs[i / 2] & 0x0c00);
                        acc1[2] += yl[i + 16] * (qs[i / 2] & 0x0030);
                        acc2[2] += yl[i + 17] * (qs[i / 2] & 0x3000);
                        acc1[3] += yl[i + 24] * (qs[i / 2] & 0x00c0);
                        acc2[3] += yl[i + 25] * (qs[i / 2] & 0xc000);
                    }
                    if (ds4_slots6_sum6_nofold) {
                        // NO-FOLD DIAGNOSTIC (605). All 32 masked multiply-adds ran
                        // and both accumulators are consumed; the scale fold --
                        // four nibbles, four high nibbles, both half reads and the
                        // dmin term -- is replaced by a bare sum. GARBAGE output.
                        sumf[row] += acc1[0] + acc1[1] + acc1[2] + acc1[3]
                                   + acc2[0] + acc2[1] + acc2[2] + acc2[3];
                        qs += args.nb01 / 2;
                        sc += args.nb01;
                        dh += args.nb01 / 2;
                        continue;
                    }
                    const float dall = (float)dh[0];
                    const float dmin = (float)dh[1] * 1.f / 16.f;
                    sumf[row] += dall * ((acc1[0] + 1.f / 256.f * acc2[0]) * (sc[0] & 0xF) * 1.f /  1.f +
                                         (acc1[1] + 1.f / 256.f * acc2[1]) * (sc[2] & 0xF) * 1.f /  4.f +
                                         (acc1[2] + 1.f / 256.f * acc2[2]) * (sc[4] & 0xF) * 1.f / 16.f +
                                         (acc1[3] + 1.f / 256.f * acc2[3]) * (sc[6] & 0xF) * 1.f / 64.f) -
                                 dmin * (sumy[0] * (sc[0] & 0xF0) + sumy[1] * (sc[2] & 0xF0) +
                                         sumy[2] * (sc[4] & 0xF0) + sumy[3] * (sc[6] & 0xF0));
                    }
                }

                qs += args.nb01 / 2;
                sc += args.nb01;
                dh += args.nb01 / 2;
            }

            y4 += 4 * QK_K;
        }
    }

    device float *dst_f32 = (device float *)(dst + (ulong)token * args.nb1);
    for (short row = 0; row < NR0 && first_row + row < (int)args.ne0; ++row) {
        const float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) dst_f32[first_row + row] = sum_all;
    }
}
