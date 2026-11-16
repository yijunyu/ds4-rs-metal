//! The batched session walk must reproduce the serial one, bit for bit.
//!
//! `V41DecodeSession::step_batch` exists so several slots can be stepped through
//! ONE shared position in a single pass over the layer stack, which is the shape
//! the four-slot server needs. The whole claim is that this is a *scheduling*
//! change and not a numerical one: every session must see exactly the state it
//! would have seen from its own `step` call, so that batching cannot be used to
//! buy throughput by quietly changing what is computed.
//!
//! **Each arm gets its own runner, and that is not incidental.** The bridge keeps
//! one device window mirror per (slot, layer), and `v41_bridge.rs` documents the
//! consequence: within a slot the window is uploaded on first use and thereafter
//! only the newly written row is copied, which is correct for a session decoding
//! in order and WRONG for any session that starts on a ring another session has
//! already advanced. Reusing slot 0 for both arms therefore compares the serial
//! arm's stale rows against the batched arm's fresh ones, and reports it as if
//! batching changed the arithmetic. Two runners make the two arms independent;
//! an earlier revision of this file reused the slots and failed at position 1
//! for exactly that reason.
//!
//! The comparison is per position and per slot, on raw `f32::to_bits()`. A
//! missing device or shard set SKIPs and says so. A *reference* walk that fails
//! to run is a hard panic, never a skip: a skip there would leave the treatment
//! compared against nothing while the harness reported PASS.

use std::path::PathBuf;

use ds4_metal::v41_runner::{V41DecodeRunner, V41DecodeSession};

fn iq1s_dir() -> PathBuf {
    match std::env::var("DS4_V41_IQ1S_DIR") {
        Ok(d) => PathBuf::from(d),
        Err(_) => PathBuf::from("/Volumes/Data/coder/IQ2_XXS"),
    }
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Distinct token stream per slot, walked over `positions` positions, so the
/// comparison covers re-entry (position 1 onward) and not only the cold step.
fn token_streams(n: usize, positions: usize) -> Vec<Vec<i32>> {
    (0..n)
        .map(|i| {
            (0..positions)
                .map(|p| 100 + (i as i32) * 41 + (p as i32) * 7)
                .collect()
        })
        .collect()
}

/// The serial reference: `n` independent sessions, each stepped one token at a
/// time through its own stream.
fn serial_walk(runner: &V41DecodeRunner, toks: &[Vec<i32>], n: usize) -> Option<Vec<Vec<Vec<u32>>>> {
    let mut sessions: Vec<V41DecodeSession> = Vec::with_capacity(n);
    for i in 0..n {
        match V41DecodeSession::with_slot(runner, i) {
            Ok(s) => sessions.push(s),
            Err(e) => {
                eprintln!("SKIP: serial session {i} would not open ({e}). Nothing was compared.");
                return None;
            }
        }
    }
    let positions = toks[0].len();
    let mut out: Vec<Vec<Vec<u32>>> = vec![Vec::with_capacity(positions); n];
    for pos in 0..positions {
        for i in 0..n {
            // If the serial reference fails we panic rather than skip: a skipped
            // reference would leave the treatment compared against nothing.
            match sessions[i].step(toks[i][pos]) {
                Ok(logits) => out[i].push(bits(logits)),
                Err(e) => panic!("the serial reference walk did not run (slot {i}, pos {pos}): {e}"),
            }
        }
    }
    for (i, s) in sessions.iter().enumerate() {
        assert_eq!(
            s.position() as usize,
            positions,
            "serial slot {i} ended at position {} after {positions} steps",
            s.position()
        );
    }
    Some(out)
}

/// The treatment: `n` sessions handed to one batched call per position.
fn batched_walk(runner: &V41DecodeRunner, toks: &[Vec<i32>], n: usize) -> Option<Vec<Vec<Vec<u32>>>> {
    let mut sessions: Vec<V41DecodeSession> = Vec::with_capacity(n);
    for i in 0..n {
        match V41DecodeSession::with_slot(runner, i) {
            Ok(s) => sessions.push(s),
            Err(e) => {
                eprintln!("SKIP: batched session {i} would not open ({e}). Nothing was compared.");
                return None;
            }
        }
    }
    let positions = toks[0].len();
    let mut out: Vec<Vec<Vec<u32>>> = vec![Vec::with_capacity(positions); n];
    for pos in 0..positions {
        let tokens: Vec<i32> = (0..n).map(|i| toks[i][pos]).collect();
        let mut refs: Vec<&mut V41DecodeSession> = sessions.iter_mut().collect();
        if let Err(e) = V41DecodeSession::step_batch(&mut refs, &tokens) {
            panic!("the batched walk did not run at pos {pos}: {e}");
        }
        for i in 0..n {
            out[i].push(bits(sessions[i].logits()));
        }
    }
    for (i, s) in sessions.iter().enumerate() {
        assert_eq!(
            s.position() as usize,
            positions,
            "batched slot {i} ended at position {} after {positions} steps",
            s.position()
        );
    }
    Some(out)
}

fn compare_and_report(want: &[Vec<Vec<u32>>], got: &[Vec<Vec<u32>>], n: usize, label: &str) {
    let mut cmp = 0usize;
    for i in 0..n {
        assert_eq!(
            want[i].len(),
            got[i].len(),
            "slot {i}: the two arms walked {} vs {} positions",
            want[i].len(),
            got[i].len()
        );
        for pos in 0..want[i].len() {
            let (a, b) = (&want[i][pos], &got[i][pos]);
            assert_eq!(
                a.len(),
                b.len(),
                "slot {i} pos {pos}: logits width {} vs {}",
                a.len(),
                b.len()
            );
            let diff = a.iter().zip(b.iter()).filter(|(x, y)| x != y).count();
            assert_eq!(
                diff, 0,
                "slot {i} pos {pos}: {diff} of {} logits differ between the serial and \
                 batched walks; batching is supposed to be a scheduling change, not a \
                 numerical one",
                a.len()
            );
            cmp += a.len();
        }
    }
    // Vacuity guard: a pass that compared zero values proves nothing.
    assert!(cmp > 0, "{label}: the gate compared ZERO values; it proves nothing");
    eprintln!(
        "{label}: {n} slots x {} positions, {cmp} logits bit-compared, all equal",
        want[0].len()
    );
}

/// Open the two arms on two runners, walk both, and compare. Shared by the two
/// identity tests so they cannot drift apart in how they set the arms up.
fn run_identity_gate(label: &str, n: usize, positions: usize) {
    let dir = iq1s_dir();
    if !dir.is_dir() {
        eprintln!("SKIP: no shard set at {}. Nothing was compared.", dir.display());
        return;
    }
    let toks = token_streams(n, positions);

    let serial_runner = match V41DecodeRunner::open(&dir) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("SKIP: the reference runner would not open ({e}). Nothing was compared.");
            return;
        }
    };
    let Some(want) = serial_walk(&serial_runner, &toks, n) else {
        return;
    };

    // A SEPARATE runner: the batched arm must not start on a ring the serial arm
    // has already advanced. See the file header.
    let batched_runner = match V41DecodeRunner::open(&dir) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("SKIP: the batched runner would not open ({e}). Nothing was compared.");
            return;
        }
    };
    let Some(got) = batched_walk(&batched_runner, &toks, n) else {
        return;
    };

    compare_and_report(&want, &got, n, label);
}

/// The four-slot shape the server needs, at the size `MAX_DECODE_SLOTS` allows.
/// Three positions, so re-entry is covered.
#[test]
fn the_batched_session_walk_is_bit_identical_to_the_serial_one() {
    run_identity_gate("batched session walk", 4, 3);
}

/// The N == 1 case on its own, so a failure here is not confused with a failure
/// that only appears when several slots share the pass.
#[test]
fn the_batched_session_walk_at_n1_is_bit_identical() {
    run_identity_gate("batched session walk (N=1)", 1, 3);
}

/// Position is a convergence key: `step_batch` must refuse sessions that have
/// consumed different numbers of tokens, because it walks one shared position.
/// A gate that only exercised the happy path would not notice if this invariant
/// quietly became a no-op.
#[test]
fn step_batch_refuses_sessions_at_different_positions() {
    let dir = iq1s_dir();
    if !dir.is_dir() {
        eprintln!("SKIP: no shard set at {}. Nothing was compared.", dir.display());
        return;
    }
    let runner = match V41DecodeRunner::open(&dir) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("SKIP: the runner would not open ({e}). Nothing was compared.");
            return;
        }
    };
    let mut a = match V41DecodeSession::with_slot(&runner, 0) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("SKIP: session would not open ({e}). Nothing was compared.");
            return;
        }
    };
    let mut b = match V41DecodeSession::with_slot(&runner, 1) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("SKIP: session would not open ({e}). Nothing was compared.");
            return;
        }
    };
    if let Err(e) = a.step(100) {
        panic!("the setup step did not run: {e}");
    }
    // `a` is now at position 1, `b` at 0: the two have consumed different numbers
    // of tokens and cannot share one position.
    assert_ne!(
        a.position(),
        b.position(),
        "the setup did not desynchronise the positions, so this gate would pass vacuously"
    );
    let mut refs: Vec<&mut V41DecodeSession> = vec![&mut a, &mut b];
    let err = V41DecodeSession::step_batch(&mut refs, &[107, 213])
        .expect_err("step_batch accepted sessions at different positions");
    let msg = format!("{err}");
    assert!(
        msg.contains("position"),
        "step_batch refused, but for the wrong reason: {msg}"
    );
    eprintln!("step_batch refused desynchronised sessions, as intended: {msg}");
}
