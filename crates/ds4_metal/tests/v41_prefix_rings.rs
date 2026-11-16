//! The device-ring snapshot/restore that makes prefix reuse byte-identical.
//!
//! The first version of the cache cloned `V41State` and replayed the engram, and
//! was deterministically wrong: the host rings are only the first-use template,
//! the mix chain blits each new KV row into the DEVICE ring, and that ring is
//! 128 rows deep, so a later session overwrites the prefix. The fix snapshots
//! the rings and restores them on adopt. This test exercises exactly that
//! round-trip without the model: write distinct rings into a few layers,
//! snapshot, clobber them, restore, and compare.
#![cfg(target_os = "macos")]

use ds4_metal::v41_bridge::V41Bridge;

#[test]
fn a_window_snapshot_restores_the_rings_it_captured() {
    let bridge = match V41Bridge::open() {
        Ok(b) => b,
        Err(e) => {
            eprintln!("no Metal bridge here: {e}");
            return;
        }
    };
    let hd = 8u32;
    let cap = (128 * hd) as usize;
    let a: Vec<f32> = (0..cap).map(|i| i as f32).collect();
    let b: Vec<f32> = (0..cap).map(|i| -(i as f32) - 1.0).collect();

    // Slot 0 throughout: this test is about the snapshot/restore round-trip
    // for ONE session's rings. `42adf2b` keyed the device mirrors by
    // (slot, layer), so the round-trip is now per-slot and slot 0 is the
    // single-session case the assertions below were written against.
    bridge.ensure_window(0, 3, &a, hd).expect("layer 3 window");
    bridge.ensure_window(0, 7, &b, hd).expect("layer 7 window");
    let snap = bridge.window_snapshot(0);
    assert_eq!(snap[3].as_ref().expect("layer 3")[5], 5.0);
    assert_eq!(snap[7].as_ref().expect("layer 7")[5], -6.0);

    // Clobber both layers with the other ring, as a decoding session would.
    let mut clobbered = snap.clone();
    clobbered[3] = Some(b.clone());
    clobbered[7] = Some(a.clone());
    bridge.window_restore(0, &clobbered).expect("clobber");
    let mid = bridge.window_snapshot(0);
    assert_eq!(mid[3].as_ref().unwrap()[5], -6.0, "clobber did not land");

    // Restoring the snapshot must bring the captured rings back exactly.
    bridge.window_restore(0, &snap).expect("restore");
    let back = bridge.window_snapshot(0);
    for layer in [3usize, 7] {
        let want = snap[layer].as_ref().expect("captured layer");
        let got = back[layer].as_ref().expect("restored layer");
        assert_eq!(
            want.iter().map(|f| f.to_bits()).collect::<Vec<u32>>(),
            got.iter().map(|f| f.to_bits()).collect::<Vec<u32>>(),
            "layer {layer} differs after a snapshot/restore round-trip"
        );
    }
}
