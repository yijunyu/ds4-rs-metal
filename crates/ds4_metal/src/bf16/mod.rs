//! Hand-written bf16 safetensors inference engine (single command buffer, all
//! GPU-resident) for dense Qwen2 models (e.g. DeepSeek-R1-Distill-Qwen-1.5B).
//!
//! Ported from the standalone `deepseek_metal` crate (130 tok/s decode on M1
//! Ultra) so `ds4-server` can serve **safetensors** models through the same
//! `open → new → prefill → step → logits → pos` shape it uses for GGUF engines,
//! offering users both formats. Kernels (`templates/*.metal`) are embedded via
//! `include_str!`; weights load directly through the `safetensors` crate (no
//! candle). Tokenization is handled server-side by the format-agnostic `Vocab`
//! (`ds4_server::backend::vocab_from_tokenizer_json`).

#[cfg(target_os = "macos")]
mod engine;
#[cfg(target_os = "macos")]
mod model;

#[cfg(target_os = "macos")]
pub use engine::{Bf16DecodeRunner, Bf16DecodeSession};
