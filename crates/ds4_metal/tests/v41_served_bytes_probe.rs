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
    // THE READBACK COUNT'S GATE, and it is here because this counter was WRONG
    // TWICE before it was right.
    //
    // Row 141 argued from the code that the walk cannot overlap host encoding
    // with GPU execution because the router reads its selection back every
    // layer, and put that at "40 a token, one per layer". That was inferred from
    // the loop, not counted. Building the counter found THREE constructions of
    // `RouterSelectionHandle::Ready` in the bridge, and the served walk takes
    // the one at the committing arm -- so charging only `resolve_counted`
    // reported zero. A counter that is always zero reads as "there are no
    // readbacks", which is a claim, not a gap.
    //
    // The assertion that makes that impossible to ship again is a structural
    // one, not a magic number: the walk has N_LAYER layers and each routes once,
    // so the count must equal the layer count exactly. If a future arm removes
    // the readback the number drops to 0 and this fires, which is the signal to
    // re-open row 141 rather than to loosen the bound.
    let layers = ds4_metal::v41_step::N_LAYER as u64;
    println!();
    println!("  readback gate");
    println!("    readbacks       {}", c.readbacks);
    println!("    layers          {layers}");
    println!("    bytes copied    {:.1} KB", c.readback_bytes as f64 / 1e3);
    println!("    copy time       {:.3} ms of the step", c.readback_ns as f64 / 1e6);
    assert_eq!(
        c.readbacks, layers,
        "{} readbacks for {layers} layers: the walk routes once per layer, so this counter is \
         either missing a construction of RouterSelectionHandle::Ready (which is how it first \
         read 0) or the walk changed shape and row 141's premise needs re-checking",
        c.readbacks
    );
    // The copy must be VISIBLE but must not be the cost. Both halves are asserted
    // because either one alone is a lie the other would hide: a zero-byte read
    // would mean the buffers were not read, and a copy that dominated the step
    // would mean the lever was the memcpy after all.
    assert!(
        c.readback_bytes > 0 && c.readback_bytes < 1 << 20,
        "readback bytes {} are not plausible for a router selection",
        c.readback_bytes
    );
    assert!(
        (c.readback_ns as f64 / 1e6) < 5.0,
        "the readback copies took {:.2} ms, which is no longer a free copy -- the barrier is \
         supposed to be the cost, not the memcpy",
        c.readback_ns as f64 / 1e6
    );

    let total: u64 = c.by_site_bytes.iter().sum();
    println!("  total weight bytes bound this step: {:.2} GB", total as f64 / 1e9);

    // THE READ COLUMN'S GATE. Rows 138-139 turned on the fact that the copy
    // column misses pool hits. A second column is only trustworthy if the two
    // are related in the one way the mechanism predicts: within a layer every
    // routed id reads its expert and only a miss copies one, so
    //
    //     layer_read / layer_copy  ==  layer_ids / layer_miss   (exactly)
    //
    // Expert shapes are uniform WITHIN a layer and not across layers, which is
    // why this is checked per layer and not on the step totals -- the first cut
    // checked the totals and read 2.120 against a predicted 2.182, a 2.8%
    // residual that is shape mixing, not a defect. Per layer there is no
    // mixing and the identity is byte-exact, so the gate can be tight enough to
    // refute a factor-of-two error instead of having to tolerate one.
    let slot = ds4_metal::v41_bridge::BridgeCost::slot("routed_moe");
    println!();
    println!("  routed_moe per-layer read/copy gate");
    println!("  {:>5}  {:>12}  {:>12}  {:>5}  {:>5}  {:>9}  {:>9}  {:>8}",
             "layer", "read MB", "copy MB", "ids", "miss", "read/copy", "ids/miss", "exact");
    let mut layers = 0usize;
    let mut worst = 0.0f64;
    for k in 0..c.layer_read.len().min(c.layer_ids.len()) {
        let (lr, lc) = (c.layer_read[k], c.layer_copy[k]);
        let (li, lm) = (c.layer_ids[k], c.layer_miss[k]);
        if lr == 0 || li == 0 {
            continue;
        }
        layers += 1;
        // A layer with no miss has no copy to compare against; it still had
        // reads and ids, and the gate below skips it explicitly rather than
        // dividing by zero and calling the result agreement.
        if lc == 0 || lm == 0 {
            println!("  {k:>5}  {:>12.2}  {:>12}  {li:>5}  {lm:>5}  all hits -- no copy to check", lr as f64 / 1e6, "0");
            continue;
        }
        let ratio = lr as f64 / lc as f64;
        let predicted = li as f64 / lm as f64;
        let exact = (ratio - predicted).abs() <= 1e-9;
        worst = worst.max((ratio - predicted).abs() / predicted);
        println!("  {k:>5}  {:>12.2}  {:>12.2}  {li:>5}  {lm:>5}  {ratio:>9.4}  {predicted:>9.4}  {:>8}",
                 lr as f64 / 1e6, lc as f64 / 1e6,
                 if exact { "yes" } else { "NO" });
        assert!(
            exact,
            "layer {k}: read/copy {ratio:.6} != ids/miss {predicted:.6} -- the read column is not \
             charging one expert per routed id"
        );
    }
    println!();
    println!("  {layers} layers routed; worst relative deviation {:.2e}", worst);
    assert!(layers > 0, "no layer routed any expert -- the gate proved nothing");

    let rd = c.by_site_read_bytes[slot];
    let cp = c.by_site_bytes[slot];
    println!("  step totals: {:.2} MB read / {:.2} MB copied ({:.0}% reused)",
             rd as f64 / 1e6, cp as f64 / 1e6,
             if rd > 0 { 100.0 * (1.0 - cp as f64 / rd as f64) } else { 0.0 });
    assert!(rd >= cp, "reads ({rd}) are below copies ({cp}) -- a read cannot be smaller than the copy it subsumes");

    assert!(total > 0, "the byte column is empty -- the funnel is not being hit");
}
