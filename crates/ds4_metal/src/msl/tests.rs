#[cfg(test)]
mod tests {
    use ds4_engine::kernel_ir::{KernelBackend, MoeMatvec};

    use crate::msl::MetalIntrinsics;

    #[test]
    fn emit_iq2_xxs_sum6_snapshot() {
        let backend = MetalIntrinsics;
        let kernel = MoeMatvec::iq2_xxs_sum6();
        let msl = backend.emit_moe_matvec(&kernel);
        assert!(msl.contains("kernel void ds4_kernel_mul_mv_id_iq2_xxs_sum6_f32("));
        assert!(msl.contains("constexpr short NW  = 32;"));
        assert!(msl.contains("constexpr short NSG = 2;"));
        assert!(msl.contains("constexpr short NR0 = 4;"));
        assert!(msl.contains("svalues[256]"));
        assert!(msl.contains("ssigns[128]"));
        assert!(msl.contains("for (int expert_slot = 0; expert_slot < 6;"));
        assert!(msl.contains("simd_sum(sumf[row])"));
        assert!(msl.contains("* 0.25f"));
    }

    #[test]
    fn emit_iq2_xxs_pair_swiglu_snapshot() {
        let backend = MetalIntrinsics;
        let kernel = MoeMatvec::iq2_xxs_pair_swiglu();
        let msl = backend.emit_moe_matvec(&kernel);
        assert!(msl.contains("kernel void ds4_kernel_mul_mv_id_iq2_xxs_pair_swiglu_f32("));
        assert!(msl.contains("sumg[NR0]"));
        assert!(msl.contains("sumu[NR0]"));
        assert!(msl.contains("silu"));
        assert!(msl.contains("route_weight"));
        assert!(msl.contains("clamp_value"));
        assert!(msl.contains("* 66u"));
    }
}
