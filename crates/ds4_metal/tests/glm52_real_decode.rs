//! REAL-MODEL gate for GLM split-K: decode speed on GLM-5.2 with hybrid memory+SSD residency.
//!
//! The synthetic harness showed 43-54x (latent) and 17.7-23.1x (row) on the MLA attention
//! kernels, but that is one kernel in isolation. This measures what actually matters: decode
//! tok/s on the real 211 GB model on a 128 GB box, where DS4_SSD_STREAM pages weights from SSD.
//!
//! ⚠ THE HONEST RISK: if decode is I/O-bound on SSD streaming, a 20-50x attention win can be
//! almost invisible. A small end-to-end delta here would NOT mean the kernel is wrong -- it
//! would mean attention is not the binding constraint in capacity mode. Both readings are
//! useful and the test reports enough to tell them apart.
//!
//! Loads ONCE and flips DS4_GLM_SPLITK between step batches, since the flag is read per encode
//! call -- a second 211 GB load would cost more than the measurement.
//!
//!   DS4_GLM_GGUF=~/models/glm5.2-iq2xxs/GLM-5.2-...gguf DS4_SSD_STREAM=1 \
//!     cargo test -p ds4_metal --release --test glm52_real_decode -- --ignored --nocapture

#![cfg(target_os = "macos")]

use ds4_engine::gguf::GgufFile;
use ds4_engine::tokenizer::Vocab;
use ds4_metal::glm5_session::{GlmDecodeRunner, GlmDecodeSession};

#[test]
#[ignore]
fn glm52_decode_splitk_real_model() {
    let Ok(p) = std::env::var("DS4_GLM_GGUF") else {
        eprintln!("SKIP: DS4_GLM_GGUF unset");
        return;
    };
    let path = std::path::PathBuf::from(
        p.strip_prefix("~/")
            .map(|r| format!("{}/{r}", std::env::var("HOME").unwrap()))
            .unwrap_or(p),
    );
    if !path.is_file() {
        eprintln!("SKIP: not a file: {}", path.display());
        return;
    }
    let ctx: u32 = std::env::var("GLM_CTX")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(4096);
    let nstep: usize = std::env::var("GLM_STEPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(6);

    eprintln!(
        "loading {} (ctx={ctx}) — 211 GB with SSD streaming, this takes a while …",
        path.display()
    );
    let t0 = std::time::Instant::now();
    let g = GgufFile::open(&path).expect("gguf");
    let vocab = Vocab::from_gguf(&g).expect("vocab");
    let runner = GlmDecodeRunner::open(&path, ctx).expect("runner");
    eprintln!("loaded in {:.1}s", t0.elapsed().as_secs_f64());

    let text = "The maintenance crew documented an irregular vibration in the turbine housing \
                during the night shift, noting the amplitude rose as temperature fell. "
        .repeat(24);
    let toks: Vec<i32> = vocab.encode(&text).into_iter().map(|t| t as i32).collect();
    println!("\nprompt = {} tokens", toks.len());

    let mut s = GlmDecodeSession::new(&runner);
    let tp = std::time::Instant::now();
    s.prefill(&toks).expect("prefill");
    println!("prefill {:.2}s", tp.elapsed().as_secs_f64());

    // Interleave the two paths so SSD cache state and any thermal drift hit both arms.
    let mut serial = Vec::new();
    let mut splitk = Vec::new();
    let mut tok = 100i32;
    for i in 0..nstep {
        for (on, acc) in [("0", &mut serial), ("1", &mut splitk)] {
            std::env::set_var("DS4_GLM_SPLITK", on);
            let t0 = std::time::Instant::now();
            s.step(tok).expect("step");
            acc.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        tok = 100 + (i as i32 % 5);
    }
    std::env::remove_var("DS4_GLM_SPLITK");
    serial.sort_by(|a, b| a.partial_cmp(b).unwrap());
    splitk.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let (ms_s, ms_k) = (serial[serial.len() / 2], splitk[splitk.len() / 2]);
    println!();
    println!(
        "decode @ctx~{}  serial {:.1} ms ({:.2} tok/s)   split-K {:.1} ms ({:.2} tok/s)   {:.2}x",
        toks.len(),
        ms_s,
        1000.0 / ms_s,
        ms_k,
        1000.0 / ms_k,
        ms_s / ms_k
    );
    println!(
        "min: serial {:.1} ms  split-K {:.1} ms",
        serial[0], splitk[0]
    );
    println!();
    println!("If the ratio is ~1x, decode is I/O-bound on SSD streaming and attention is not the");
    println!("binding constraint in capacity mode -- that is a real result, not a broken kernel.");
}
