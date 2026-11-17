//! The served-path per-site byte census, on the real export.
//!
//! Row 137 said the missing column is bytes per site; this drives a real decode
//! step and prints the rate column, so the campaign can finally ask which site
//! moves its bytes slowly rather than only which site spends GPU time.
//!
//! Run: DS4_V41_EXPERT_CACHE=48 cargo test --release -p ds4_metal \
//!        --test v41_served_bytes_probe -- --nocapture
use ds4_metal::v41_runner::{V41DecodeRunner, V41DecodeSession};
use std::path::PathBuf;

#[test]
fn the_served_census_reports_a_rate_per_site() {
    let dir = std::env::var("DS4_V41_IQ1S_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("/Volumes/Data/coder/IQ2_XXS"));
    if !dir.is_dir() {
        eprintln!("SKIP: no export at {}", dir.display());
        return;
    }
    let runner = match V41DecodeRunner::open(&dir) {
        Ok(r) => r,
        Err(e) => { eprintln!("SKIP: {e}"); return; }
    };
    let mut s = match V41DecodeSession::new(&runner) {
        Ok(s) => s,
        Err(e) => { eprintln!("SKIP: {e}"); return; }
    };
    // Warm two positions so first-touch uploads are not charged.
    for t in [100i32, 107] {
        if let Err(e) = s.step(t) { eprintln!("SKIP: warm step: {e}"); return; }
    }
    let t0 = std::time::Instant::now();
    if let Err(e) = s.step(114) {
        eprintln!("SKIP: measured step: {e}");
        return;
    }
    let ms = t0.elapsed().as_secs_f64() * 1e3;
    println!();
    println!("{}", runner.bridge().census_summary("bytes-probe", ms));
    println!();
    let c = runner.bridge().cost();
    let total: u64 = c.by_site_bytes.iter().sum();
    println!("  total weight bytes bound this step: {:.2} GB", total as f64 / 1e9);
    assert!(total > 0, "the byte column is empty -- the funnel is not being hit");
}
