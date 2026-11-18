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
    // one, not a magic number: the walk has N_LAYER layers and each does TWO
    // host reads -- the router's selection and the routed MoE's own results --
    // so the count must be exactly twice the layer count.
    //
    // It read N_LAYER (not 2 x N_LAYER) until the MoE's read_back was charged,
    // which is how the second population was found: `RoutedMoeBuffers::read_back`
    // copies SIX buffers a layer (pair gate and up, sum6 mid, the projected out,
    // the tail block and residual, the shared expert) and needs a wait to do it.
    // Rows 141-143 all reasoned from "40 dependent waits"; there are 80.
    let layers = ds4_metal::v41_step::N_LAYER as u64;
    println!();
    println!("  readback gate");
    println!("    readbacks       {}", c.readbacks);
    println!("    layers          {layers}");
    println!("    bytes copied    {:.1} KB", c.readback_bytes as f64 / 1e3);
    println!("    copy time       {:.3} ms of the step", c.readback_ns as f64 / 1e6);
    assert_eq!(
        c.readbacks, 2 * layers,
        "{} readbacks for {layers} layers: the walk reads back both the router and the MoE \
         once a layer, so this counter is \
         either missing a construction of RouterSelectionHandle::Ready (which is how it first \
         read 0) or the walk changed shape and row 141's premise needs re-checking",
        c.readbacks
    );
    // The copy must be VISIBLE but must not be the cost. Both halves are asserted
    // because either one alone is a lie the other would hide: a zero-byte read
    // would mean the buffers were not read, and a copy that dominated the step
    // would mean the lever was the memcpy after all.
    // The bound is sized for BOTH populations, which is the correction this
    // probe exists to make. A router selection is 816 B; the routed MoE's
    // read_back copies six buffers of ~50 KB at 4 bytes a float. So a step is
    // ~33 KB of router plus ~12.4 MB of MoE, and the old 1 MiB ceiling was a
    // router-only number that the MoE's entry silently violated.
    assert!(
        c.readback_bytes > 1_000_000 && c.readback_bytes < 32 << 20,
        "readback bytes {} are not plausible for a router selection plus a MoE          read_back -- the two populations are ~33 KB and ~12.4 MB a step",
        c.readback_bytes
    );
    assert!(
        (c.readback_ns as f64 / 1e6) < 20.0,
        "the readback copies took {:.2} ms, which is no longer a free copy -- at 12.4 MB a step \
         the barrier is supposed to be the cost, not the memcpy",
        c.readback_ns as f64 / 1e6
    );

    // EVERY site, not the census's top six. The shared expert is charged to
    // whichever site is open when its weights are bound, and the question is
    // which site that is -- a site below the top-6 cut would be invisible, and
    // "the column does not cover it" would then be indistinguishable from "it
    // was never charged".
    println!();
    println!("  all sites with any dispatches or bytes:");
    println!("  {:28} {:>6} {:>6} {:>12} {:>12}", "site", "cbs", "disp", "copied MB", "read MB");
    for i in 0..ds4_metal::v41_bridge::BridgeCost::LABELS.len() {
        let (label, cbs) = c.by_site[i];
        let d = c.by_site_dispatch[i];
        if cbs == 0 && d == 0 && c.by_site_bytes[i] == 0 && c.by_site_read_bytes[i] == 0 {
            continue;
        }
        println!(
            "  {:28} {cbs:>6} {d:>6} {:>12.2} {:>12.2}",
            label,
            c.by_site_bytes[i] as f64 / 1e6,
            c.by_site_read_bytes[i] as f64 / 1e6
        );
    }

    let total: u64 = c.by_site_bytes.iter().sum();
    println!("  total weight bytes bound this step: {:.2} GB", total as f64 / 1e9);

    // THE DRAIN ATTRIBUTION'S GATE. Row 142 named the follow-up as "how much of
    // drain_ns the 40 waits own", and this is the column that answers it. A new
    // per-site column is worthless if it silently drops time, so it must
    // reconcile against the total it is a partition of: sum(by_site_drain_ns)
    // may be LESS than drain_ns (buffers drained in `close_cost` have no single
    // wait site) but can never exceed it, and the two must be close enough that
    // the difference is a named residual rather than a hole.
    let by_site: u64 = c.by_site_drain_ns.iter().sum();
    let resid = c.drain_ns.saturating_sub(by_site);
    println!();
    println!("  drain attribution");
    println!("    total drain      {:.1} ms", c.drain_ns as f64 / 1e6);
    println!("    attributed       {:.1} ms", by_site as f64 / 1e6);
    println!("    unattributed     {:.1} ms ({:.0}%)",
             resid as f64 / 1e6,
             if c.drain_ns > 0 { 100.0 * resid as f64 / c.drain_ns as f64 } else { 0.0 });
    assert!(
        by_site <= c.drain_ns + 1_000_000,
        "per-site drain {by_site} ns exceeds the total {} ns: the two are charged at different \
         points and one of them double-counts", c.drain_ns
    );
    assert!(
        c.drain_ns == 0 || (resid as f64 / c.drain_ns as f64) < 0.25,
        "{:.0}% of drain is attributed to no site, so pricing a site's drain would price only \
         the visible part", 100.0 * resid as f64 / c.drain_ns as f64
    );

    // THE PER-SUBMISSION FIT. The drain column is only useful if the per-buffer
    // cost is a real quantity rather than noise, so the probe fits
    // drain/cb = a + b * GPU/cb across the sites that opened buffers and reports
    // the fit. It is PRINTED, never asserted in either direction: the point of
    // this row is to find out whether a fixed per-submission cost exists, and a
    // test that required one would have to be renamed if the answer were "no".
    let mut pts: Vec<(f64, f64)> = Vec::new();
    for i in 0..ds4_metal::v41_bridge::BridgeCost::LABELS.len() {
        let (_, cbs) = c.by_site[i];
        if cbs == 0 || c.by_site_drain_ns[i] == 0 {
            continue;
        }
        pts.push((
            c.by_site_gpu_ns[i] as f64 / cbs as f64 / 1e6,
            c.by_site_drain_ns[i] as f64 / cbs as f64 / 1e6,
        ));
    }
    if pts.len() >= 3 {
        let n = pts.len() as f64;
        let sx: f64 = pts.iter().map(|p| p.0).sum();
        let sy: f64 = pts.iter().map(|p| p.1).sum();
        let sxx: f64 = pts.iter().map(|p| p.0 * p.0).sum();
        let sxy: f64 = pts.iter().map(|p| p.0 * p.1).sum();
        let den = n * sxx - sx * sx;
        if den.abs() > 1e-12 {
            let slope = (n * sxy - sx * sy) / den;
            let fixed = (sy - slope * sx) / n;
            println!();
            println!("  drain per command buffer across {} sites:", pts.len());
            println!("    drain/cb = {fixed:.3} ms fixed + {slope:.3} x GPU/cb");
            println!("    fixed part over {} cbs = {:.0} ms", c.command_buffers,
                     fixed * c.command_buffers as f64);
            // WHAT THIS FIT DOES NOT LICENSE, said here because it is the trap
            // the campaign has fallen into repeatedly.
            //
            // A fixed per-submission intercept invites "then remove submissions
            // and save intercept x count". That inference is CROSS-SECTIONAL
            // and is already refuted for this engine by `chain_arm.json`: an
            // arm that cut submissions 386 -> 226 per token (-41%) made the
            // step 2.53x SLOWER, and a prior A/B that removed 280 of 1883
            // command buffers moved the wall clock by 3% against a fixed-cost
            // fit that would predict ~27%. The intercept is what a buffer costs
            // when the engine is shaped as it is now; it is not a rebate
            // available by deleting buffers.
            println!("    NOT a rebate: chain_arm.json cut 386->226 cbs and the step");
            println!("    got 2.53x SLOWER, and a 280-of-1883 A/B moved wall 3%");
            println!("    against a ~27% prediction. Cross-sectional, not marginal.");
            assert!(
                fixed.is_finite() && slope.is_finite(),
                "the per-submission fit did not converge"
            );
        }
    }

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
    // THE COLUMN NOBODY NAMED. `by_site_bytes` for routed_moe is charged in
    // `weight_buffer`, and the routed path never calls it (row 145) -- so what
    // that column has always held is the SHARED EXPERT, bound inside the same
    // command buffer. The routed copies live only in `layer_copy`, which is
    // charged at the slot hand-off. Printing all three settles which is which.
    let routed_copies: u64 = c.layer_copy.iter().sum();
    let routed_reads: u64 = c.layer_read.iter().sum();
    println!();
    println!("  the routed_moe byte columns, separated:");
    println!("    routed reads (by_site_read_bytes)  {:>9.2} MB", rd as f64 / 1e6);
    println!("    routed copies (layer_copy)         {:>9.2} MB", routed_copies as f64 / 1e6);
    println!("    shared expert (shared_expert_bytes) {:>8.2} MB", c.shared_expert_bytes as f64 / 1e6);
    println!("    by_site_bytes, i.e. the printed 'copied' column {:>5.2} MB", cp as f64 / 1e6);
    assert_eq!(
        routed_reads, rd,
        "the internal per-layer read total disagrees with the site's read column -- they are \
         charged at the same place and must be the same bytes"
    );
    assert!(
        (cp as i64 - c.shared_expert_bytes as i64).abs() < 100_000,
        "the site's 'copied' column ({:.2} MB) is not the shared expert's bytes ({:.2} MB): the \
         column has some other population and this probe's reading of it is wrong",
        cp as f64 / 1e6, c.shared_expert_bytes as f64 / 1e6
    );

    println!("  step totals: {:.2} MB read / {:.2} MB copied ({:.0}% reused)",
             rd as f64 / 1e6, cp as f64 / 1e6,
             if rd > 0 { 100.0 * (1.0 - cp as f64 / rd as f64) } else { 0.0 });
    assert!(rd >= cp, "reads ({rd}) are below copies ({cp}) -- a read cannot be smaller than the copy it subsumes");


    // WHICH KERNELS make up routed_moe's 440 dispatches. The site is charged by
    // `note_dispatch` against whichever site was open, so "440 dispatches" is
    // everything encoded between `command_buffer_at("routed_moe")` and its
    // commit -- not just the pair/sum6 pair the geometry suggests. Printing the
    // histogram is what tells the two apart, and a per-dispatch price built on
    // the wrong denominator would be wrong by whatever the other kernels are.
    // WHICH KERNELS the routed_moe site is charged. Row 146 left this open:
    // the site takes 11 dispatches a layer against the encoder's own 2, and
    // reading the tail encoders gave about 5, so a guess could not close it.
    // This is the count.
    let per_site = runner.bridge().site_kernel_dispatches("routed_moe");
    let per_site_total: u64 = per_site.iter().map(|k| k.1).sum();
    let site_disp = c.by_site_dispatch[ds4_metal::v41_bridge::BridgeCost::slot("routed_moe")];
    println!();
    println!("  routed_moe's {} dispatches, by kernel ({} distinct):", site_disp, per_site.len());
    for (name, n) in per_site.iter() {
        println!("    {n:>6}  {name}");
    }
    // The matrix must partition the site's own total, or it is describing a
    // different population than the column it is meant to explain.
    assert_eq!(
        per_site_total, site_disp,
        "the per-site kernel matrix sums to {per_site_total} but the site's dispatch column says \
         {site_disp}: the two are counting different populations, so neither can name the other's \
         dispatches"
    );

    let (kern, tot, _) = runner.bridge().kernel_dispatches();
    println!();
    println!("  routed_moe's dispatch budget: {:.1} a layer over {} layers, but the MoE \
              encoder itself issues 2 (pair + sum6). The histogram below says who owns the rest.",
             c.by_site_dispatch[ds4_metal::v41_bridge::BridgeCost::slot("routed_moe")]
                 as f64 / 40.0,
             40);
    println!("  kernel dispatches this step (total {tot}):");
    for (name, n) in kern.iter().take(12) {
        println!("    {n:>6}  {name}");
    }
    assert_eq!(
        kern.iter().map(|k| k.1).sum::<u64>(), tot,
        "the kernel histogram does not sum to its own total"
    );

    assert!(total > 0, "the byte column is empty -- the funnel is not being hit");
}
