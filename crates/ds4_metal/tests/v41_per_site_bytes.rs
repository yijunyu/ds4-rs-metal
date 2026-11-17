//! Does the new per-site byte column actually fill, and does it reconcile with
//! the bytes a matvec is known to have bound?
//!
//! A column that reads zero everywhere is indistinguishable from "no traffic" —
//! the exact failure mode the campaign has recorded for `bytes_up` (its own doc
//! says a field that was always zero would read as 'no readbacks' rather than
//! 'not measured'). So this drives ONE matvec whose weight size is known
//! exactly and asserts the site's byte counter moved by that amount.
#[test]
fn the_per_site_byte_column_reconciles_with_the_weight_it_bound() {
    let b = match ds4_metal::v41_bridge::V41Bridge::open() {
        Ok(b) => b,
        Err(e) => { eprintln!("no Metal bridge: {e}"); return; }
    };
    // 5120 x 2304 f32 = 47,185,920 bytes, the shared expert's gate shape.
    let (in_dim, out_dim) = (5120u32, 2304u32);
    let w = vec![0u8; in_dim as usize * out_dim as usize * 4];
    let x = vec![0.01f32; in_dim as usize];
    b.reset_cost();
    let _ = b.matmul_f32(&w, in_dim, out_dim, &x).expect("matvec");
    let c = b.cost();
    let total: u64 = c.by_site_bytes.iter().sum();
    let want = w.len() as u64;
    eprintln!("per-site bytes charged: {total} (weight is {want})");
    eprintln!("{}", b.census_summary("byte-probe", 1.0));
    assert_eq!(total, want,
        "the byte column charged {total} for a {want}-byte weight: the funnel \
         (weight_buffer) is not seeing every binding, or the site is closed when \
         the bind happens");
}
