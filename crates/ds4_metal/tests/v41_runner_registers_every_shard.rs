//! The SERVING path must declare the shard set once and then register every shard.
//!
//! `V41Bridge::register_model` does not add a mapping, it REPLACES the list — and
//! clears the pread span registry and the no-copy window cache with it. The walk
//! fixture in `v41_decode_step_runs.rs` has always used only the additive call and
//! records what the replacing one costs: *"weights from the four the bridge does not
//! know [about are copied] … 6.34 GiB a token; `register_mapping` is per shard."*
//!
//! `V41DecodeRunner::open_sharded` called `register_model` inside its per-shard
//! loop, so exactly one shard stayed registered and the serving path paid that
//! 6.34 GiB on every token, silently: nothing errors, the logits are identical,
//! and the only observable is the upload volume.
//!
//! So this gate is about a quantity, not a shape. It asserts the mappings COUNT,
//! and then that a warm token uploads a token's worth of activations rather than
//! the model's worth of weights. The slab is subtracted because the expert slab is
//! charged to `bytes_up` by design (`charge_up` at the copy site) and is 1.8 GB of
//! legitimate per-token traffic.
#![cfg(target_os = "macos")]

use ds4_metal::v41_runner::{V41DecodeRunner, V41DecodeSession};
use std::path::PathBuf;

fn iq1s_dir() -> PathBuf {
    std::env::var("DS4_V41_IQ1S_DIR").map(PathBuf::from).unwrap_or_else(|_| {
        let home = std::env::var("HOME").unwrap_or_default();
        PathBuf::from(format!("{home}/models/DeepSeek-V4.1-Flash-1017-UD-IQ1_S"))
    })
}

#[test]
fn the_serving_path_registers_every_shard_and_uploads_a_token_not_a_model() {
    let dir = iq1s_dir();
    if !dir.is_dir() {
        eprintln!("SKIP: no shard set at {}. Nothing was checked.", dir.display());
        return;
    }
    let runner = V41DecodeRunner::open(&dir).expect("open the shard set");
    let shards = runner.armed_spans().1;
    assert!(
        shards > 1,
        "this gate is about a shard set, and the export reports {shards} shard(s)"
    );
    // The count is the defect: one registered mapping is the state that produced
    // the 6.34 GiB, and it is the same state `open_sharded` now refuses to return.
    assert_eq!(
        runner.bridge().registered_mappings(),
        shards,
        "only {} of {shards} shards are registered for no-copy weight binding, so \
         every weight in the others is copied to the device on every token",
        runner.bridge().registered_mappings()
    );

    let mut session = V41DecodeSession::new(&runner).expect("a decode session");
    // The FIRST token pays the windows' page faults and any host widening cache;
    // it is the steady state that the no-copy binding is supposed to hold.
    session.step(100).expect("position 0");
    runner.bridge().reset_cost();
    let started = std::time::Instant::now();
    session.step(107).expect("position 1");
    let warm_ms = started.elapsed().as_secs_f64() * 1e3;
    let c = runner.bridge().cost();
    let weights = c.bytes_up.saturating_sub(c.slab_bytes);
    eprintln!(
        "serving path: {warm_ms:.0} ms warm token, {} shards registered, uploaded \
         {:.2} GiB total, {:.2} GiB of it weights ({:.2} GiB slab, {} upload buffers)",
        shards,
        c.bytes_up as f64 / (1024.0 * 1024.0 * 1024.0),
        weights as f64 / (1024.0 * 1024.0 * 1024.0),
        c.slab_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        c.uploads,
    );
    // A token's own activations are well under this; the model's weights are not.
    assert!(
        weights < 512 * 1024 * 1024,
        "a warm token uploaded {} MiB of weights: the no-copy binding is not in \
         force for the shards that hold them",
        weights / (1024 * 1024)
    );
}
