//! Round 68: what a REFUSED Metal allocation looks like from Rust.
//!
//! `inkling2_session`'s `alloc_check` rests on one premise: a failed
//! `newBufferWithLength:` returns nil, and objc answers a nil object with
//! zeros, so the refusal shows itself as `length() == 0` and a null
//! `contents()` rather than as a panic or a Rust `Option`. If that premise is
//! wrong, the guard either never fires or fires on healthy buffers, and
//! round 68's "0 refused allocations" would mean nothing.
//!
//! No command buffer, no kernel, no dispatch: this allocates and reads two
//! properties. It cannot disturb another tenant's GPU work.

#[test]
fn a_refused_allocation_reads_as_zero_length_and_null_contents() {
    let Some(device) = metal::Device::system_default() else {
        eprintln!("no Metal device; skipping");
        return;
    };
    let opts = metal::MTLResourceOptions::StorageModeShared;

    // Positive control: a healthy allocation must pass the guard's test, or
    // the guard would fire on every buffer in the engine.
    let want = 4 * 1024 * 1024usize;
    let ok = device.new_buffer(want as u64, opts);
    assert!(
        ok.length() as usize >= want && !ok.contents().is_null(),
        "a 4 MB shared buffer read as length {} contents {:?}",
        ok.length(),
        ok.contents()
    );

    // The refusal: one byte past what this device will hand out at all.
    let cap = device.max_buffer_length();
    assert!(cap > 0, "maxBufferLength reads 0");
    let refused = device.new_buffer(cap + 1, opts);
    let len = refused.length();
    let contents_null = refused.contents().is_null();
    eprintln!(
        "maxBufferLength {cap} B; asking for {} B gives length {len} B, contents null = {contents_null}",
        cap + 1
    );
    assert!(
        len == 0 || contents_null,
        "a refused allocation answered length {len} with non-null contents: \
         alloc_check cannot see a refusal on this OS and the guard must be rewritten"
    );
}
