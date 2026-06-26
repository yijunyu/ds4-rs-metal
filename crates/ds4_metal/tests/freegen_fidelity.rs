//! freegen_fidelity — map WHERE the fast chunk-prefill diverges from the faithful
//! per-token path in ANSWER QUALITY, with a teacher-forced fidelity metric.
//!
//! The failure mode of chunk-prefill on long free generation is NOT byte-garbage
//! (ascii stays 1.0); it is a fluent-but-WRONG answer. ascii/unique-token metrics
//! miss this. So we score the fast path against the faithful per-token path as an
//! oracle:
//!   1. per-token prefill  -> greedy oracle answer R (the correct answer)
//!   2. chunk prefill       -> TEACHER-FORCE R; at each position check whether the
//!      chunk state's argmax equals the oracle token.
//!
//!   RAR (Reference Agreement Rate) = fraction of positions chunk agrees with the
//!      oracle. 1.0 = the fast path would emit the identical correct answer; lower
//!      = semantic divergence. Teacher-forcing removes greedy-drift confounds.
//!   FDI (First-Divergence Index) = first position where chunk's argmax != oracle.
//!   PPL_oracle = perplexity of the oracle answer under the chunk state (1.0 ideal).
//!
//!   DS4_GGUF=~/models/ds4flash-q2.gguf DS4_PROBE_PROMPT=essay.txt \
//!   [DS4_FIDELITY_LENS=1024,1550,2048,3000] [DS4_FREEGEN_LEN=48] \
//!   cargo test --release --test freegen_fidelity -- --nocapture
//!
//! Runs the whole length sweep in ONE process. (Previously re-opening
//! `DecodeRunner` leaked the model `MTLResidencySet` and SIGSEGV'd after ~5
//! opens; fixed by `impl Drop for MetalState` in macos.rs, which detaches and
//! releases the set so the ~78 GB pin drops with each runner.)
//!
//! Baseline map (DS4-Flash q2, 48-tok answers, greedy): RAR 0.75@1024 → 0.73@1550
//! → 0.60@2048 → 0.67@3000; ppl_oracle 2.4→5.7→8.3→6.0. Free-gen derails once RAR
//! drops below ~0.7 (between 1024 and 2048) — no length is both fast AND faithful,
//! which is why the app forces per-token prefill (ds4_app_ffi/src/lib.rs).
use ds4_engine::gguf::{GgufFile, MetaValue};
use ds4_engine::tokenizer::Vocab;
use ds4_metal::decode_runner::{DecodeRunner, DecodeSession};

fn meta_i32(g: &GgufFile, k: &str) -> Option<i32> {
    match g.get_meta(k)? {
        MetaValue::U32(v) => Some(*v as i32),
        MetaValue::I32(v) => Some(*v),
        MetaValue::U64(v) => Some(*v as i32),
        _ => None,
    }
}
fn argmax(l: &[f32]) -> i32 {
    let mut b = 0i32;
    let mut bv = f32::MIN;
    for (i, &v) in l.iter().enumerate() {
        if v > bv {
            bv = v;
            b = i as i32;
        }
    }
    b
}
/// log P(token=t) under logits l, via a stable log-softmax.
fn logprob(l: &[f32], t: usize) -> f32 {
    let m = l.iter().cloned().fold(f32::MIN, f32::max);
    let mut s = 0.0f64;
    for &v in l {
        s += ((v - m) as f64).exp();
    }
    (l[t] - m) - (s.ln() as f32)
}

#[test]
fn freegen_fidelity() {
    let Ok(p) = std::env::var("DS4_GGUF") else {
        eprintln!("SKIP: DS4_GGUF unset");
        return;
    };
    let path = std::path::PathBuf::from(&p);
    if !path.is_file() {
        eprintln!("SKIP: DS4_GGUF not a file");
        return;
    }
    let ppath = std::env::var("DS4_PROBE_PROMPT").expect("set DS4_PROBE_PROMPT");
    let text = std::fs::read_to_string(&ppath).expect("read prompt");
    let n_dec: usize = std::env::var("DS4_FREEGEN_LEN")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(48);
    let lens: Vec<usize> = std::env::var("DS4_FIDELITY_LENS")
        .unwrap_or_else(|_| "1024,1550,2048,3000".into())
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();

    let g = GgufFile::open(&path).expect("gguf");
    let vocab = Vocab::from_gguf(&g).expect("vocab");
    let eos = meta_i32(&g, "tokenizer.ggml.eos_token_id").unwrap_or(-1);
    let full: Vec<i32> = vocab.encode(&text).into_iter().map(|t| t as i32).collect();
    eprintln!(
        "[fidelity] full prompt = {} tok; lens={:?}; n_dec={}",
        full.len(),
        lens,
        n_dec
    );

    // Fresh runner per call so KV state can never leak between paths/lengths.
    let gen_oracle = |prompt: &[i32]| -> Vec<i32> {
        std::env::set_var("DS4_PREFILL_PERTOKEN", "1");
        std::env::remove_var("DS4_PREFILL_CHUNK");
        let runner = DecodeRunner::open(&path, 128).expect("open pt");
        let mut s = DecodeSession::new(&runner);
        s.prefill(prompt).expect("prefill pt");
        let mut out = Vec::new();
        for _ in 0..n_dec {
            let t = argmax(s.logits());
            if t == eos {
                break;
            }
            out.push(t);
            if s.step(t).is_err() {
                break;
            }
        }
        out
    };
    // Teacher-force the oracle answer R through the chunk-prefilled state.
    let chunk_tf = |prompt: &[i32], r: &[i32]| -> (usize, f32, usize) {
        std::env::set_var("DS4_PREFILL_PERTOKEN", "0");
        std::env::set_var("DS4_PREFILL_CHUNK", "8192");
        let runner = DecodeRunner::open(&path, 128).expect("open chunk");
        let mut s = DecodeSession::new(&runner);
        s.prefill(prompt).expect("prefill chunk");
        let (mut agree, mut slp, mut fdi) = (0usize, 0.0f32, r.len());
        for (i, &tok) in r.iter().enumerate() {
            let l = s.logits();
            if argmax(l) == tok {
                agree += 1;
            } else if fdi == r.len() {
                fdi = i;
            }
            slp += logprob(l, tok as usize);
            if s.step(tok).is_err() {
                break;
            }
        }
        (agree, slp, fdi)
    };

    eprintln!(
        "\n  LEN | RAR   | first-div | ppl_oracle | oracle answer (per-token, the ground truth)"
    );
    eprintln!(
        "------+-------+-----------+------------+---------------------------------------------"
    );
    for &len in &lens {
        let prompt: Vec<i32> = if len < full.len() {
            full[full.len() - len..].to_vec()
        } else {
            full.clone()
        };
        let r = gen_oracle(&prompt);
        if r.is_empty() {
            eprintln!(
                "{:>5} | oracle produced 0 tokens (immediate EOS)",
                prompt.len()
            );
            continue;
        }
        let (agree, slp, fdi) = chunk_tf(&prompt, &r);
        let rar = agree as f32 / r.len() as f32;
        let ppl = (-slp / r.len() as f32).exp();
        let otext: String = vocab
            .decode(&r.iter().map(|&t| t as u32).collect::<Vec<_>>())
            .unwrap_or_default()
            .replace('\n', " ");
        let otext: String = otext.chars().take(88).collect();
        eprintln!(
            "{:>5} | {:.3} |  {:>3}/{:>3}  | {:>9.2}  | {}",
            prompt.len(),
            rar,
            fdi,
            r.len(),
            ppl,
            otext
        );
    }
    eprintln!("\n[fidelity] RAR=1.0 ⇒ chunk reproduces the faithful answer exactly; lower ⇒ semantic divergence.");
}
