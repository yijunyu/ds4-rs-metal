//! Do the tap's stage names actually name what the reference recorded?
//!
//! Eleven stages were added to `v41_step::Stage` after the walk moved into the
//! library, each mapped to a name read off the reference's dump — and a name is
//! a guess until something confirms it. The gate that would confirm them
//! (`v41_forward`) needs a model that is not on this machine, so a wrong mapping
//! could sit here indefinitely looking fine.
//!
//! The dump records each value's COUNT as well as its hash, and that is enough:
//! a stage's width is fixed by the shape, so if `Stage::dump_name_and_width`
//! says `hc_attn_split` is 24 values and the dump's `hc_attn_split` rows are 24
//! values, the name and the local agree. Eleven distinct widths agreeing is not
//! a coincidence, and none of it needs the weights.
//!
//! This does NOT verify the values — only that each tap is pointed at the stage
//! it claims. The hashes are `v41_forward`'s job, wherever its model is mounted.

use ds4_metal::v41_gpu::EXPECTED;
use ds4_metal::v41_step::Stage;
use std::collections::BTreeMap;

const STAGES: &str = include_str!("v41_ref/france_meander_stages.tsv");

/// `stage name -> the value counts the dump records for it`.
fn counts_by_stage() -> BTreeMap<String, Vec<u32>> {
    let mut m: BTreeMap<String, Vec<u32>> = BTreeMap::new();
    for l in STAGES.lines() {
        let f: Vec<&str> = l.split('\t').collect();
        if f.len() < 5 {
            continue;
        }
        if let Ok(n) = f[3].parse::<u32>() {
            m.entry(f[2].to_string()).or_default().push(n);
        }
    }
    m
}

#[test]
fn every_tapped_stage_names_a_dump_stage_of_the_same_width() {
    let shape = EXPECTED;
    let dump = counts_by_stage();
    assert!(dump.len() > 30, "the dump parsed to only {} stages", dump.len());

    let mut checked = 0usize;
    for stage in Stage::ALL {
        let Some((name, width)) = stage.dump_name_and_width(&shape) else {
            continue;
        };
        let recorded = dump
            .get(name)
            .unwrap_or_else(|| panic!("{stage:?} claims the dump stage {name:?}, which it has no rows for"));
        // Every row for a stage must have the same width, or the name covers
        // more than one thing and the mapping is not well defined.
        let first = recorded[0];
        assert!(
            recorded.iter().all(|n| *n == first),
            "{name:?} has rows of differing widths {recorded:?}, so it names more than one value"
        );
        assert_eq!(
            first, width,
            "{stage:?} is mapped to {name:?}, but the dump records {name:?} as {first} values \
             and the shape makes that local {width} -- the mapping is wrong"
        );
        checked += 1;
    }
    eprintln!("{checked} tapped stages name a dump stage of the matching width");
    assert!(checked >= 16, "only {checked} stages were checked, which cannot be the tap");
}

/// Anti-vacuity: the width check must be able to fail. `pre` is 4 values and
/// `moe_route_logits` is 384, so swapping any two mappings would be caught.
#[test]
fn the_widths_are_distinctive_enough_to_catch_a_swap() {
    let shape = EXPECTED;
    let mut widths: Vec<(&str, u32)> = Stage::ALL
        .iter()
        .filter_map(|s| s.dump_name_and_width(&shape))
        .collect();
    widths.sort_by_key(|(_, w)| *w);
    let distinct: std::collections::BTreeSet<u32> = widths.iter().map(|(_, w)| *w).collect();
    eprintln!("{} stages across {} distinct widths: {:?}", widths.len(), distinct.len(), distinct);
    // Several stages legitimately share d_embd, so this is not "all distinct";
    // it is "enough spread that the check is not vacuous".
    assert!(
        distinct.len() >= 5,
        "only {} distinct widths, so the check could not tell most mappings apart",
        distinct.len()
    );
}

/// And the stages the reference dumps that NOTHING taps, so the remaining
/// evidence is visible rather than forgotten.
#[test]
fn report_the_dump_stages_no_tap_reads() {
    let shape = EXPECTED;
    let tapped: std::collections::BTreeSet<&str> = Stage::ALL
        .iter()
        .filter_map(|s| s.dump_name_and_width(&shape).map(|(n, _)| n))
        .collect();
    let dump = counts_by_stage();
    let untapped: Vec<(&String, u32)> = dump
        .iter()
        .filter(|(n, _)| !tapped.contains(n.as_str()))
        .map(|(n, c)| (n, c[0]))
        .collect();
    eprintln!(
        "the reference dumps {} stages; {} are tapped, {} are not:",
        dump.len(),
        tapped.len(),
        untapped.len()
    );
    for (n, w) in &untapped {
        eprintln!("    {n:24} {w:6} values");
    }
    // Not a failure. The point is that the number is in the open: each one is a
    // free assertion for whoever has the model, and a divergence localises
    // further with every one added.
    assert!(!untapped.is_empty() || tapped.len() == dump.len());
}
