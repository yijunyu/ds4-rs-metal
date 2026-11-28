//! Hardware-agnostic kernel intermediate representation.
//!
//! This module captures the ALGORITHM of a GPU kernel — tiling, loop
//! structure, dequant pattern, accumulation and reduction — without
//! referencing any target.  Backend crates implement `KernelBackend`
//! to emit target-specific code:
//!
//!   - `ds4_metal::msl::MetalIntrinsics` → MSL (Apple GPU)
//!   - (future) `ascendc_codegen::AscendIntrinsics` → AscendC (Huawei NPU)
//!   - (future) CUDA, ROCm, ...

// ── Quantization formats ──────────────────────────────────────────────

/// Quantization format descriptor.  Knows block layout and codebook
/// requirements; the actual dequant arithmetic is in the backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QuantFormat {
    Iq2Xxs,
    Iq1S,
    Iq1M,
    Iq2Xs,
    Q2K,
    Q5K,
}

impl QuantFormat {
    pub fn block_bytes(self) -> u32 {
        match self {
            Self::Iq2Xxs => 66,
            Self::Iq1S => 50,
            Self::Iq1M => 56,
            Self::Iq2Xs => 74,
            Self::Q2K => 84,
            Self::Q5K => 176,
        }
    }

    pub fn qk(self) -> u32 {
        256
    }

    pub fn needs_codebook(self) -> bool {
        matches!(self, Self::Iq2Xxs | Self::Iq1S | Self::Iq1M | Self::Iq2Xs)
    }

    /// Scale factor applied after SIMD reduction (format-specific).
    pub fn output_scale(self) -> f32 {
        match self {
            Self::Iq2Xxs => 0.25,
            _ => 1.0,
        }
    }
}

// ── Kernel description ────────────────────────────────────────────────

/// How experts are iterated in the outer loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MoeVariant {
    /// One token visits N expert slots sequentially (tgpig.y = token).
    Sum6,
    /// Gate+up dual accumulation; fused SwiGLU + route_weight.
    PairSwiglu,
}

/// How partial sums are reduced and written out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reduction {
    SimdSumScale,
    SimdSumSwiglu,
}

/// Diagnostic mode for microbenchmarking.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum DiagnosticMode {
    #[default]
    None,
    LoadOnly,
    NoDot,
    NoFold,
}

/// Hardware-agnostic MoE matvec kernel description.
#[derive(Debug)]
pub struct MoeMatvec {
    pub name: String,
    pub quant: QuantFormat,
    pub variant: MoeVariant,
    pub reduction: Reduction,
    pub warp_width: u16,
    pub warps_per_group: u16,
    pub rows_per_warp: u16,
    pub n_expert_slots: u16,
    pub diagnostic: DiagnosticMode,
}

impl MoeMatvec {
    pub fn iq2_xxs_sum6() -> Self {
        Self {
            name: "ds4_kernel_mul_mv_id_iq2_xxs_sum6_f32".into(),
            quant: QuantFormat::Iq2Xxs,
            variant: MoeVariant::Sum6,
            reduction: Reduction::SimdSumScale,
            warp_width: 32,
            warps_per_group: 2,
            rows_per_warp: 4,
            n_expert_slots: 6,
            diagnostic: DiagnosticMode::None,
        }
    }

    pub fn iq2_xxs_pair_swiglu() -> Self {
        Self {
            name: "ds4_kernel_mul_mv_id_iq2_xxs_pair_swiglu_f32".into(),
            quant: QuantFormat::Iq2Xxs,
            variant: MoeVariant::PairSwiglu,
            reduction: Reduction::SimdSumSwiglu,
            warp_width: 32,
            warps_per_group: 2,
            rows_per_warp: 4,
            n_expert_slots: 1,
            diagnostic: DiagnosticMode::None,
        }
    }
}

// ── Backend trait ─────────────────────────────────────────────────────

/// A backend that emits kernel source from a hardware-agnostic description.
pub trait KernelBackend {
    fn emit_moe_matvec(&self, kernel: &MoeMatvec) -> String;
}
