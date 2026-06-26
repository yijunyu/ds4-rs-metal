//! Per-kernel decode breakdown for a Laguna GGUF.
//!
//! `LagunaDecodeSession::profile()` benches each decode kernel category and
//! ranks them by per-token cost, but nothing invoked it, so the numbers behind
//! a decode rate were never visible. Knowing WHICH kernel owns the time is the
//! difference between optimising the bottleneck and optimising something that
//! rounds to zero.
//!
//!   DS4_GGUF=<path> cargo run --release -p ds4_metal --bin laguna_profile

use anyhow::Result;
use ds4_metal::laguna_session::{LagunaDecodeRunner, LagunaDecodeSession};
use std::path::PathBuf;

fn main() -> Result<()> {
    let path: PathBuf = std::env::var("DS4_GGUF")
        .map(PathBuf::from)
        .map_err(|_| anyhow::anyhow!("set DS4_GGUF to a Laguna GGUF path"))?;
    let ctx: u32 = std::env::var("DS4_CTX")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(8192);
    eprintln!("laguna_profile: opening {} (ctx={ctx})", path.display());
    let runner = LagunaDecodeRunner::open(&path, ctx)?;
    let mut session = LagunaDecodeSession::new(&runner);
    session.profile()
}
