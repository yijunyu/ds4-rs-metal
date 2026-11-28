mod intrinsics;
#[cfg(test)]
#[path = "tests.rs"]
mod tests;

pub use ds4_engine::kernel_ir::{
    DiagnosticMode, KernelBackend, MoeMatvec, MoeVariant, QuantFormat, Reduction,
};
pub use intrinsics::MetalIntrinsics;
