//! What does `simdgroup_float8x8::thread_elements()` actually map to?
//!
//! MSL leaves simdgroup_matrix storage layout unspecified — the sanctioned access is
//! `simdgroup_load`/`simdgroup_store`. A register-resident softmax must read the fragment in
//! place, so this establishes the lane->(row,col) mapping by measurement before any kernel
//! depends on it. Guessing here would be exactly the kind of assumption that has been wrong
//! repeatedly in this campaign.
//!
//!   cargo test -p ds4_metal --release --test simdgroup_layout_probe -- --ignored --nocapture

#![cfg(target_os = "macos")]

use ds4_metal::MetalDispatcher;

#[test]
#[ignore]
fn simdgroup_float8x8_lane_layout() {
    let d = MetalDispatcher::new().expect("dispatcher");
    let v = d.probe_simdgroup_layout();
    println!("\nlane -> (row,col) for simdgroup_float8x8, element (r,c) = r*8+c\n");
    let mut rows_per_lane = Vec::new();
    for lane in 0..32usize {
        let e: Vec<usize> = (0..4).map(|i| v[lane * 4 + i] as usize).collect();
        let rc: Vec<String> = e
            .iter()
            .map(|x| format!("(r{},c{})", x / 8, x % 8))
            .collect();
        println!("  lane {lane:2}: {}", rc.join(" "));
        rows_per_lane.push((e[0] / 8, e[1] / 8));
    }
    // What a register-resident softmax needs: all elements a lane holds lie in ONE row, and
    // the lanes covering a row are reachable by XOR masks (so simd_shuffle_xor reduces it).
    // MEASURED on M1 Ultra: lane l holds row = 4*((l>>4)&1) + ((l>>1)&3), cols
    // 4*((l>>3)&1) + 2*(l&1) + {0,1}. A row's four lanes are {2r, 2r+1, 2r+8, 2r+9} -- NOT
    // consecutive -- so the reduction masks are 1 and 8, not 1 and 2.
    let same_row = rows_per_lane.iter().all(|(x, y)| x == y);
    println!("\n  all elements of a lane in ONE row : {same_row}");
    if same_row {
        // Check the closed form, and that each row's lanes form an XOR group {1,8}.
        let mut formula_ok = true;
        let mut xor_ok = true;
        for lane in 0..32usize {
            let want_row = 4 * ((lane >> 4) & 1) + ((lane >> 1) & 3);
            if rows_per_lane[lane].0 != want_row {
                formula_ok = false;
                println!(
                    "  lane {lane}: row {} != closed form {want_row}",
                    rows_per_lane[lane].0
                );
            }
        }
        for r in 0..8usize {
            let lanes: Vec<usize> = (0..32).filter(|&l| rows_per_lane[l].0 == r).collect();
            let base = lanes[0];
            let expect: Vec<usize> = vec![base, base ^ 1, base ^ 8, base ^ 9];
            let mut a = lanes.clone();
            a.sort();
            let mut b = expect.clone();
            b.sort();
            if a != b {
                xor_ok = false;
                println!("  row {r}: lanes {a:?} not an XOR{{1,8}} group");
            }
        }
        println!("  closed form row = 4*((l>>4)&1) + ((l>>1)&3) : {formula_ok}");
        println!("  each row's lanes form an XOR{{1,8}} group     : {xor_ok}");
        println!(
            "\n  => register-resident softmax via simd_shuffle_xor(1)/(8) is {}",
            if formula_ok && xor_ok {
                "VIABLE"
            } else {
                "NOT viable as structured"
            }
        );
        // half8x8 must match, since P is written into a half fragment in registers.
        let mut half_matches = true;
        for lane in 0..32usize {
            for i in 0..2usize {
                let f = v[lane * 4 + i] as usize;
                let h = v[128 + lane * 4 + i] as usize;
                if f != h {
                    half_matches = false;
                    println!(
                        "  lane {lane} el{i}: float=(r{},c{}) half=(r{},c{})",
                        f / 8,
                        f % 8,
                        h / 8,
                        h % 8
                    );
                }
            }
        }
        println!("  simdgroup_half8x8 layout == float8x8 layout : {half_matches}");
        // THE DECISIVE COMPARISON: accumulator layout vs loaded layout.
        let mut acc_matches = true;
        let mut shown = 0;
        for lane in 0..32usize {
            for i in 0..2usize {
                let loaded = v[lane * 4 + i] as usize;
                let accum = v[256 + lane * 4 + i] as usize;
                if loaded != accum {
                    acc_matches = false;
                    if shown < 6 {
                        println!(
                            "  lane {lane:2} el{i}: loaded=(r{},c{})  ACCUMULATOR=(r{},c{})",
                            loaded / 8,
                            loaded % 8,
                            accum / 8,
                            accum % 8
                        );
                        shown += 1;
                    }
                }
            }
        }
        println!("  ACCUMULATOR layout == loaded layout      : {acc_matches}");
        if !acc_matches {
            println!(
                "\n  => mmar reads the QK^T ACCUMULATOR with the LOADED mapping. That is the bug."
            );
        }
        // WRITE semantics — the thing mmar depends on to build P and the diagonal.
        let by_value: Vec<f32> = (0..32).map(|l| v[320 + l]).collect();
        let by_ref: Vec<f32> = (0..32).map(|l| v[352 + l]).collect();
        let val_ok = by_value.iter().any(|x| (*x - 7.0).abs() < 1e-3);
        let ref_ok = by_ref.iter().any(|x| (*x - 9.0).abs() < 1e-3);
        println!(
            "  write via `auto x = thread_elements()`   : {}",
            if val_ok {
                "LANDS"
            } else {
                "DISCARDED (auto deduces a COPY)"
            }
        );
        println!(
            "  write via `thread auto &x = ...`         : {}",
            if ref_ok { "LANDS" } else { "DISCARDED" }
        );
        if !val_ok && ref_ok {
            println!("\n  => mmar built P and the diagonal through the by-value form, so those");
            println!("     writes were silently dropped. THAT is the bug.");
        }
        assert!(
            half_matches,
            "half8x8 lane layout differs from float8x8 -- writing P into a half fragment \
                 in registers would scatter it"
        );
        assert!(
            formula_ok && xor_ok,
            "simdgroup lane layout differs from the one the register-resident softmax \
                 assumes -- that kernel must not be used on this GPU"
        );
    } else {
        println!(
            "\n  => a lane spans multiple rows; row-wise reduction needs a different\n     \
                  shuffle pattern than the current 4-lanes-per-row scheme."
        );
    }
}
