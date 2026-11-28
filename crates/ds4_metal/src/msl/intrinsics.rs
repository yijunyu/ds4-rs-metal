use ds4_engine::kernel_ir::{KernelBackend, MoeMatvec, MoeVariant, QuantFormat};
use std::fmt::Write;

/// Metal Shading Language backend.  Emits MSL source strings from
/// hardware-agnostic kernel descriptions.
///
/// An AscendC backend would implement the same `KernelBackend` trait,
/// replacing threadgroup/simdgroup/buffer primitives with
/// pipe/cube/GM-UB-L1 data movement.
pub struct MetalIntrinsics;

impl MetalIntrinsics {
    /// IQ2_XXS codebook load into threadgroup memory.
    /// Both sum6 and pair_swiglu share this exact preamble.
    fn emit_iq2xxs_codebook_load(nsg: u16) -> String {
        format!(
            r#"    threadgroup ulong svalues[256];
    threadgroup uchar ssigns[128];

    const ushort tiisg = (ushort)simd_lane;
    const ushort sgitg = (ushort)simd_id;

    {{
        const int pos = (32 * (int)sgitg + (int)tiisg) * 4;
        for (int i = 0; i < 4; ++i) svalues[pos + i] = ds4_metal_iq2xxs_grid[pos + i];
        const int pos2 = (32 * (int)sgitg + (int)tiisg) * 2;
        for (int i = 0; i < 2; ++i) ssigns[pos2 + i] = ds4_metal_ksigns_iq2xs[pos2 + i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
"#
        )
    }

    /// IQ2_XXS dequant inner loop body for ONE sub-block (4 codebook lookups × 8 weights).
    /// Single-path version (sum6): accumulates into `s`.
    fn emit_iq2xxs_dequant_single() -> &'static str {
        r#"                    device const char * rr = x_base + (uint)row * (uint)nb01 + (uint)ibl * IQ2XXS_BLOCK_BYTES;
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
                    sumf[row] += d * s;"#
    }

    /// IQ2_XXS dequant inner loop for PAIR path (gate + up dual accumulation).
    /// Uses float4 dot products and branchless sign selection.
    fn emit_iq2xxs_dequant_pair() -> &'static str {
        r#"            const device ushort *qg = (const device ushort *)(xgr + 2) + 4 * ib;
            const device ushort *qu = (const device ushort *)(xur + 2) + 4 * ib;
            const device uchar *aux8g = (const device uchar *)qg;
            const device uchar *aux8u = (const device uchar *)qu;
            const uint aux32g = (uint)qg[2] | ((uint)qg[3] << 16);
            const uint aux32u = (uint)qu[2] | ((uint)qu[3] << 16);
            const float dg = (float)(*(const device half *)xgr) * (0.5f + (aux32g >> 28));
            const float du = (float)(*(const device half *)xur) * (0.5f + (aux32u >> 28));

            float sg = 0.f;
            float su = 0.f;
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

                sg += dot(v0 * g0, sg0) + dot(v1 * g1, sg1);
                su += dot(v0 * u0, su0) + dot(v1 * u1, su1);
            }
            sumg[row] += dg * sg;
            sumu[row] += du * su;"#
    }

    /// Buffer bindings for the sum6 variant.
    fn emit_sum6_bindings() -> &'static str {
        r#"    device const  char* p0 [[ buffer(0) ]],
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
    constant uint&  nb1    [[ buffer(11) ]]"#
    }

    /// Buffer bindings for the pair_swiglu variant.
    fn emit_pair_bindings() -> &'static str {
        r#"    device const  char* p0 [[ buffer(0) ]],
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
    constant float& clamp_value    [[ buffer(21) ]]"#
    }

    /// Thread index attributes (shared across all Metal kernels).
    fn emit_thread_attrs() -> &'static str {
        r#"    uint3 tgpig    [[ threadgroup_position_in_grid ]],
    uint tid       [[ thread_index_in_threadgroup ]],
    uint simd_lane [[ thread_index_in_simdgroup ]],
    uint simd_id   [[ simdgroup_index_in_threadgroup ]]"#
    }
}

impl KernelBackend for MetalIntrinsics {
    fn emit_moe_matvec(&self, k: &MoeMatvec) -> String {
        let mut s = String::with_capacity(4096);

        // Kernel signature
        let bindings = match k.variant {
            MoeVariant::Sum6 => Self::emit_sum6_bindings(),
            MoeVariant::PairSwiglu => Self::emit_pair_bindings(),
        };
        writeln!(s, "kernel void {}(", k.name).unwrap();
        writeln!(s, "{},", bindings).unwrap();
        writeln!(s, "{}", Self::emit_thread_attrs()).unwrap();
        writeln!(s, ")").unwrap();
        writeln!(s, "{{").unwrap();

        // Constants
        writeln!(s, "    constexpr short NW  = {};", k.warp_width).unwrap();
        writeln!(s, "    constexpr short NSG = {};", k.warps_per_group).unwrap();
        writeln!(s, "    constexpr short NR0 = {};", k.rows_per_warp).unwrap();
        writeln!(s, "    constexpr int QK_K = {};", k.quant.qk()).unwrap();
        if matches!(k.variant, MoeVariant::Sum6) {
            writeln!(
                s,
                "    constexpr uint IQ2XXS_BLOCK_BYTES = {}u;",
                k.quant.block_bytes()
            )
            .unwrap();
        }
        writeln!(s).unwrap();

        // Codebook load (format-specific)
        if k.quant.needs_codebook() {
            match k.quant {
                QuantFormat::Iq2Xxs => {
                    write!(s, "{}", Self::emit_iq2xxs_codebook_load(k.warps_per_group)).unwrap();
                }
                _ => todo!("codebook load for {:?}", k.quant as u8),
            }
        }

        // Variant-specific body
        match k.variant {
            MoeVariant::Sum6 => self.emit_sum6_body(&mut s, k),
            MoeVariant::PairSwiglu => self.emit_pair_body(&mut s, k),
        }

        writeln!(s, "}}").unwrap();
        s
    }
}

impl MetalIntrinsics {
    fn emit_sum6_body(&self, s: &mut String, k: &MoeMatvec) {
        write!(
            s,
            r#"
    const uint token = tgpig.y;
    device const int32_t * token_ids  = (device const int32_t *)(p3 + (uint64_t)token * (uint64_t)nbi1);
    device const char    * token_src1 = p1 + (uint64_t)token * (uint64_t)nb12;

    const int nb   = (int)ne00 / QK_K;
    const int nb32 = nb * (QK_K / 32);
    const int first_row = ((int)tgpig.x * NSG + (int)sgitg) * NR0;
    const int ix = (int)tiisg;

    float sumf[NR0] = {{ 0.0f, 0.0f, 0.0f, 0.0f }};

    for (int expert_slot = 0; expert_slot < {n_slots}; ++expert_slot) {{
        const int32_t expert = token_ids[expert_slot];
        device const char  * x_base = p0 + (uint64_t)expert * (uint64_t)nb02 + (uint64_t)first_row * (uint64_t)nb01;
        device const float * y      = (device const float *)(token_src1 + (uint64_t)expert_slot * (uint64_t)nb11);
        device const float * y4     = y + 32 * ix;

        float yl[32];
        for (int ib32 = ix; ib32 < nb32; ib32 += 32) {{
            for (short i = 0; i < 32; ++i) yl[i] = y4[i];

            const int  ibl = ib32 / (QK_K / 32);
            const int  ib  = ib32 % (QK_K / 32);

            for (short row = 0; row < NR0; ++row) {{
                if (first_row + (int)row < (int)ne0) {{
{dequant}
                }}
            }}
            y4 += 32 * 32;
        }}
    }}

    device float * dst_f32 = (device float *)(p2 + (uint64_t)token * (uint64_t)nb1);
    for (short row = 0; row < NR0 && first_row + (int)row < (int)ne0; ++row) {{
        const float tot = simd_sum(sumf[row]);
        if (tiisg == 0) dst_f32[first_row + (int)row] = tot * {scale}f;
    }}
    (void)NW;
    (void)tid;
"#,
            n_slots = k.n_expert_slots,
            dequant = Self::emit_iq2xxs_dequant_single(),
            scale = k.quant.output_scale(),
        )
        .unwrap();
    }

    fn emit_pair_body(&self, s: &mut String, k: &MoeMatvec) {
        write!(
            s,
            r#"
    const ushort tiisg = (ushort)simd_lane;
    const ushort sgitg = (ushort)simd_id;

    const uint iid1 = tgpig.z / nei0;
    const uint idx  = tgpig.z % nei0;
    const int32_t i02 = ((device const int32_t *)(p6 + iid1 * nbi1))[idx];

    const uint i11 = idx % ne11;
    const uint i12 = iid1;

    const uint nb    = ne00 / QK_K;
    const uint nb32  = nb * (QK_K / 32);
    const uint first_row = (tgpig.x * NSG + (uint)sgitg) * NR0;

    device const uchar *xg0 = (device const uchar *)(p0 + (ulong)i02 * nb02 + (ulong)first_row * nb01);
    device const uchar *xu0 = (device const uchar *)(p1 + (ulong)i02 * nb02 + (ulong)first_row * nb01);
    device const float *y  = (device const float *)(p2 + (ulong)i11 * nb11 + (ulong)i12 * nb12);

    float sumg[NR0] = {{0.f, 0.f}};
    float sumu[NR0] = {{0.f, 0.f}};

    const float4 bit_lo = float4(0.f, 1.f, 2.f, 3.f);
    const float4 bit_hi = float4(4.f, 5.f, 6.f, 7.f);

    device const float *y4 = y + 32 * tiisg;

    for (uint ib32 = (uint)tiisg; ib32 < nb32; ib32 += 32) {{
        float yl[32];
        for (short i = 0; i < 32; ++i) yl[i] = y4[i];

        const uint ibl = ib32 / (QK_K / 32);
        const uint ib  = ib32 % (QK_K / 32);

        device const uchar *xgr = xg0 + (ulong)ibl * {block_bytes}u;
        device const uchar *xur = xu0 + (ulong)ibl * {block_bytes}u;

        for (short row = 0; row < NR0; ++row) {{
{dequant}

            xgr = xg0 + (ulong)ibl * {block_bytes}u + (ulong)(row + 1) * nb01;
            xur = xu0 + (ulong)ibl * {block_bytes}u + (ulong)(row + 1) * nb01;
        }}
        (void)bit_lo;
        (void)bit_hi;

        y4 += 32 * 32;
    }}

    device float *dst_mid_f32 = (device float *)(p5 + (ulong)idx * mid_row_stride);
    device const float *route_w = (device const float *)(p7 + (ulong)idx * weight_stride);
    const float route_weight = route_w[0];
    const float c = clamp_value;

    for (short row = 0; row < NR0; ++row) {{
        if ((uint)first_row + (uint)row >= ne0) break;
        const float sum_gate = simd_sum(sumg[row]);
        const float sum_up   = simd_sum(sumu[row]);
        if (tiisg == 0) {{
            const uint out_row = first_row + (uint)row;
            const float gate = sum_gate * {scale}f;
            const float up   = sum_up   * {scale}f;
            float g = gate;
            float u = up;
            if (c > 1.0e-6f) {{
                g = min(g, c);
                u = clamp(u, -c, c);
            }}
            const float silu = g / (1.0f + exp(-g));
            dst_mid_f32[out_row] = silu * u * route_weight;
        }}
    }}
    (void)NW;
    (void)tid;
    (void)p3;
    (void)p4;
"#,
            block_bytes = k.quant.block_bytes(),
            dequant = Self::emit_iq2xxs_dequant_pair(),
            scale = k.quant.output_scale(),
        )
        .unwrap();
    }
}
