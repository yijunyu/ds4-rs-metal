//! Measure the CHUNK-PREFILL coherence onset — the context length at which the
//! chunk path stops recalling the long-range needle ("gamma") — to set
//! DS4_CHUNK_MAX_CTX precisely (currently a conservative 2048 default).
//!
//! One model load; sweeps context lengths by taking the LAST L tokens of the
//! needle prompt (every record contains the needle, the question is at the end,
//! so any window is a valid needle test). For each L: FORCE the chunk path
//! (DS4_CHUNK_MAX_CTX=0 disables the routing gate) + full chunk stack, prefill,
//! greedy-decode, and check whether the output recalls "gamma". Onset = the
//! smallest L that fails. Chunk prefill is fast, so the whole sweep is cheap.
//!
//! Opt-in: DS4_GGUF=/path [DS4_PROBE_PROMPT=/path] [DS4_ONSET_LENS=256,512,...].
//! macOS-only.
#![cfg(target_os = "macos")]

use ds4_metal::decode_runner::{DecodeRunner, DecodeSession};
use std::path::PathBuf;

fn argmax(logits: &[f32]) -> i32 {
    let mut best = 0i32;
    let mut bv = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > bv {
            bv = v;
            best = i as i32;
        }
    }
    best
}

#[test]
fn chunk_coherence_onset_sweep() {
    let Ok(p) = std::env::var("DS4_GGUF") else {
        eprintln!("DS4_GGUF unset — skipping chunk_coherence_onset_sweep.");
        return;
    };
    let path = PathBuf::from(&p);
    if !path.is_file() {
        eprintln!("DS4_GGUF={p} not a file — skipping.");
        return;
    }
    let prompt_path = std::env::var("DS4_PROBE_PROMPT").unwrap_or_else(|_| {
        "benchmarks/ds4_msl/upstream/ds4/tests/test-vectors/prompts/long_memory_archive.txt".into()
    });
    let text =
        std::fs::read_to_string(&prompt_path).unwrap_or_else(|e| panic!("read {prompt_path}: {e}"));
    let gguf = ds4_engine::gguf::GgufFile::open(&path).expect("gguf");
    let vocab = ds4_engine::tokenizer::Vocab::from_gguf(&gguf).expect("vocab");
    let full: Vec<i32> = vocab
        .encode(text.trim_end_matches('\n'))
        .into_iter()
        .map(|t| t as i32)
        .collect();
    eprintln!("[onset] full prompt tokens = {}", full.len());

    let lens: Vec<usize> = std::env::var("DS4_ONSET_LENS")
        .ok()
        .map(|s| s.split(',').filter_map(|x| x.trim().parse().ok()).collect())
        .unwrap_or_else(|| vec![256, 512, 768, 1024, 1280, 1536, 1792, 2048, 2560, 3000]);

    let runner = DecodeRunner::open(&path, 128).expect("open");
    // Warm the expert pages resident BEFORE any chunk prefill. Without this the
    // first (cold) chunk prefills fault ~78 GB from SSD → memory pressure →
    // residency collapse → BOS, which masquerades as a length-onset. (The reliable
    // freegen protocol pre-warms implicitly by running per-token first.)
    let warmed = runner.dispatcher.warm_up_expert_pages();
    eprintln!(
        "[onset] warmed {:.1} GB of expert pages before sweep",
        warmed as f64 / 1e9
    );
    let n_dec = 40u32;
    let eos = -1i32; // detok ignores; just decode n_dec tokens

    // DS4_ONSET_AUTO=1: validate the PRODUCTION routing gate (DecodeSession::prefill)
    // — set NO chunk env at all and let the gate auto-route prompts in
    // (raw_cap, 4000] through the fast chunk stack. This is the real regression
    // guard for the wired-in default. Otherwise FORCE chunk explicitly (the
    // benchmarking path: DS4_CHUNK_MAX_CTX=0 + DS4_PREFILL_CHUNK=8192).
    let auto = std::env::var("DS4_ONSET_AUTO").ok().as_deref() == Some("1");
    if !auto {
        std::env::set_var("DS4_CHUNK_MAX_CTX", "0");
        std::env::set_var("DS4_PREFILL_CHUNK", "8192");
        // Perf knobs default to the fast batched stack but honor a caller-set value,
        // so the SYNC chunk path (e.g. DS4_CHUNK_BATCHED_IDX=0) can be measured for
        // determinism vs the nosync fast path.
        // DS4_CHUNK_SWA_KFLASH is DELIBERATELY EXCLUDED from this default-on set: it
        // has a tile-boundary hazard (tile t+1's ring stores clobber tile t's window
        // reads at chunk>raw_cap) that injects NaN at the chunk tail → deterministic
        // BOS. The nosync batched path supersedes it coherently for single-chunk
        // prefill, and production never enables it. Forcing it on here is what made
        // every prior whole-chunk coherence run read BOS (the phantom "Phase-B logic
        // bug"). Set DS4_CHUNK_SWA_KFLASH=1 explicitly only to reproduce that fault.
        for k in [
            "DS4_CHUNK_ATTN_NOSYNC",
            "DS4_CHUNK_BATCHED_IDX",
            "DS4_CHUNK_FUSED_COMP",
        ] {
            if std::env::var(k).is_err() {
                std::env::set_var(k, "1");
            }
        }
    }

    eprintln!("[onset] CHUNK-path needle ('gamma') recall vs context length:");
    let mut last_good = 0usize;
    let mut first_bad = 0usize;
    // DS4_ONSET_REPEAT=N: re-run the whole length sweep N times in ONE model-load
    // to expose run-to-run nondeterminism (the chunk path is known to flip
    // gamma-recall stochastically). Per (L, repeat) one greedy decode + recall.
    let repeats: u32 = std::env::var("DS4_ONSET_REPEAT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1);
    for rep in 0..repeats {
        for &l in &lens {
            if l > full.len() {
                continue;
            }
            let prompt = &full[full.len() - l..]; // last L tokens (records + question)
            let mut s = DecodeSession::new(&runner);
            if s.prefill(prompt).is_err() {
                eprintln!("[onset] rep={rep} L={l}: prefill ERR");
                continue;
            }
            let mut out = Vec::with_capacity(n_dec as usize);
            for _ in 0..n_dec {
                let t = argmax(s.logits());
                if t == eos {
                    break;
                }
                out.push(t as u32);
                if s.step(t).is_err() {
                    break;
                }
            }
            let txt = vocab.decode(&out).unwrap_or_default();
            let recalls = txt.to_lowercase().contains("gamma");
            if recalls {
                last_good = last_good.max(l);
            } else if first_bad == 0 {
                first_bad = l;
            }
            let head: String = txt.chars().take(72).collect();
            eprintln!(
                "[onset] rep={rep} L={l:>5}  gamma={}  | {head}",
                if recalls { "YES" } else { "no " }
            );
        }
    }
    for v in [
        "DS4_CHUNK_MAX_CTX",
        "DS4_PREFILL_CHUNK",
        "DS4_CHUNK_SWA_KFLASH",
        "DS4_CHUNK_ATTN_NOSYNC",
        "DS4_CHUNK_BATCHED_IDX",
        "DS4_CHUNK_FUSED_COMP",
    ] {
        std::env::remove_var(v);
    }
    eprintln!(
        "[onset] last length recalling gamma = {last_good}; first failing = {first_bad}. \
         ⇒ set DS4_CHUNK_MAX_CTX at/below the onset (between {last_good} and {first_bad}).",
    );
}

/// FREE-GENERATION coherence: chunk-prefill vs per-token-prefill on a REAL long
/// prompt, decoding many tokens (the mac-app's failure mode was repetition/garbage
/// on free-gen >~512 tok, which drove it to force per-token). In-process (ONE model
/// load) so it is immune to the residency collapse that makes needle-recall
/// untrustworthy on this box. Prints both texts for a coherence read.
///
/// DS4_FREEGEN_CHECK=1 DS4_GGUF=... [DS4_FREEGEN_L=600 DS4_FREEGEN_N=80 DS4_RAW_CAP=128]
#[test]
fn chunk_vs_pertoken_freegen() {
    if std::env::var("DS4_FREEGEN_CHECK").is_err() {
        eprintln!("DS4_FREEGEN_CHECK unset — skipping chunk_vs_pertoken_freegen.");
        return;
    }
    let Ok(p) = std::env::var("DS4_GGUF") else {
        eprintln!("DS4_GGUF unset — skipping.");
        return;
    };
    let path = std::path::PathBuf::from(&p);
    if !path.is_file() {
        eprintln!("DS4_GGUF not a file — skipping.");
        return;
    }
    let prompt_path = std::env::var("DS4_PROBE_PROMPT").unwrap_or_else(|_| {
        "benchmarks/ds4_msl/upstream/ds4/tests/test-vectors/prompts/long_memory_archive.txt".into()
    });
    let text =
        std::fs::read_to_string(&prompt_path).unwrap_or_else(|e| panic!("read {prompt_path}: {e}"));
    let gguf = ds4_engine::gguf::GgufFile::open(&path).expect("gguf");
    let vocab = ds4_engine::tokenizer::Vocab::from_gguf(&gguf).expect("vocab");
    let full: Vec<i32> = vocab
        .encode(text.trim_end_matches('\n'))
        .into_iter()
        .map(|t| t as i32)
        .collect();
    let l: usize = std::env::var("DS4_FREEGEN_L")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(600);
    let l = l.min(full.len());
    let n_dec: u32 = std::env::var("DS4_FREEGEN_N")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(128);
    let raw_cap: u32 = std::env::var("DS4_RAW_CAP")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(128);
    let prompt: Vec<i32> = full[full.len() - l..].to_vec();
    let runner = DecodeRunner::open(&path, raw_cap).expect("DecodeRunner::open");

    // `mode` = "chunk" | "pertoken" | "" (ambient/default routing). Returns the
    // decoded tokens + prefill/decode wall times.
    let run = |mode: &str| -> (Vec<u32>, f64, f64) {
        std::env::remove_var("DS4_PREFILL_PERTOKEN");
        std::env::remove_var("DS4_PREFILL_CHUNK");
        match mode {
            // DS4_FREEGEN_CHUNK_SIZE overrides the single-chunk default (l+8) to exercise the
            // MULTI-CHUNK path (chunk_start>0) for the multi-chunk campaign faithfulness gate.
            // DS4_FREEGEN_CHUNK_SIZE=0 leaves DS4_PREFILL_CHUNK UNSET so DecodeSession::prefill
            // AUTO-ROUTES (tests the production MULTI_CHUNK_CAP auto-route path).
            "chunk" => {
                let cs = std::env::var("DS4_FREEGEN_CHUNK_SIZE")
                    .ok()
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(l + 8);
                if cs > 0 {
                    std::env::set_var("DS4_PREFILL_CHUNK", cs.to_string());
                }
            }
            "pertoken" => std::env::set_var("DS4_PREFILL_PERTOKEN", "1"),
            _ => {}
        }
        let mut s = DecodeSession::new(&runner);
        let tpf = std::time::Instant::now();
        s.prefill(&prompt).expect("prefill");
        let pf = tpf.elapsed().as_secs_f64();
        let tdc = std::time::Instant::now();
        let mut out = Vec::with_capacity(n_dec as usize);
        let mut t = argmax(s.logits());
        out.push(t as u32);
        for _ in 1..n_dec {
            if s.step(t).is_err() {
                break;
            }
            t = argmax(s.logits());
            out.push(t as u32);
        }
        let dc = tdc.elapsed().as_secs_f64();
        std::env::remove_var("DS4_PREFILL_PERTOKEN");
        std::env::remove_var("DS4_PREFILL_CHUNK");
        (out, pf, dc)
    };
    // JOINT long-generation faithfulness score — THREE independent signals, because
    // none alone suffices (learned the hard way: distinct alone mis-flagged a coherent
    // verbose f16 output as "degenerate"; needle-recall alone misses a repetitive loop
    // that happens to contain the needle word):
    //   • max_run = longest single-token repeat → catches TOKEN loops (BOS/"aa aa").
    //   • distinct = unique/total → catches PHRASE collapse / catastrophic low diversity.
    //   • needle  = does the decoded text recall the long-range answer ("gamma") → TASK
    //     faithfulness.
    // VERDICT (joint): DEGENERATE if it loops/collapses (max_run>15 OR distinct<0.20);
    // else FAITHFUL if it recalls the needle; else DIVERGENT (coherent but wrong
    // continuation — a milder failure than degeneration). The 0.20 floor separates the
    // real collapses (0.02–0.18) from coherent-but-low-diversity (≥0.30).
    let needle = std::env::var("DS4_FREEGEN_NEEDLE")
        .unwrap_or_else(|_| "gamma".into())
        .to_lowercase();
    fn degen(v: &[u32]) -> (f32, usize) {
        if v.is_empty() {
            return (0.0, 0);
        }
        let distinct = v
            .iter()
            .copied()
            .collect::<std::collections::HashSet<u32>>()
            .len();
        let (mut run, mut mx) = (1usize, 1usize);
        for i in 1..v.len() {
            if v[i] == v[i - 1] {
                run += 1;
                mx = mx.max(run);
            } else {
                run = 1;
            }
        }
        (distinct as f32 / v.len() as f32, mx)
    }
    let verdict = |dr: f32, mx: usize, recalls: bool| {
        if dr < 0.20 || mx > 15 {
            "DEGENERATE"
        }
        // token loop or phrase collapse
        else if recalls {
            "FAITHFUL"
        }
        // coherent AND recalls the needle
        else {
            "DIVERGENT"
        } // coherent but wrong continuation
    };
    let report = |tag: &str, o: &[u32], pf: f64, dc: f64| {
        let (dr, mx) = degen(o);
        let full = vocab.decode(o).unwrap_or_default();
        let recalls = full.to_lowercase().contains(&needle);
        let head: String = full
            .chars()
            .take(300)
            .collect::<String>()
            .replace('\n', "⏎");
        eprintln!("[{tag}] prefill={:.0} decode={:.1} tok/s | distinct={:.2} max_run={mx} needle={} => {} | {}",
            l as f64 / pf.max(1e-9), o.len() as f64 / dc.max(1e-9), dr,
            if recalls { "YES" } else { "no " }, verdict(dr, mx, recalls), head);
    };
    let (chunk, cpf, cdc) = run("chunk");
    eprintln!("=== LONG-GEN COHERENCE (L={l} n_dec={n_dec} raw_cap={raw_cap}) — the interactive metric ===");
    // DS4_FREEGEN_SKIP_PERTOKEN=1: skip the (HASH_MM_ID-independent) per-token
    // reference run to halve GPU time on chunk-only A/B sweeps.
    if std::env::var("DS4_FREEGEN_SKIP_PERTOKEN").ok().as_deref() != Some("1") {
        let (pertoken, ppf, pdc) = run("pertoken");
        report("PERTOKEN", &pertoken, ppf, pdc);
    }
    report("CHUNK   ", &chunk, cpf, cdc);
}

/// TEACHER-FORCED prefill-fidelity metric (the RELIABLE discriminator the needle
/// metric wasn't). The needle-contains-"gamma" check false-positives on this prompt
/// (every record contains "gamma", so any echo scores YES). Instead: build the
/// PER-TOKEN oracle greedy sequence, then prefill via CHUNK and TEACHER-FORCE the
/// oracle tokens — at each position record whether chunk's argmax equals the oracle's
/// next token. RAR = matches/N measures whether the CHUNK prefill produces the same
/// next-token distribution as the (faithful) per-token prefill ALONG THE SAME
/// trajectory, with NO greedy-divergence cascade and NO echo confound. RAR≈1.0 ⇒
/// chunk prefill is faithful; RAR≪1 ⇒ real prefill divergence. first_mismatch = the
/// first oracle position where chunk's argmax differs (the onset within the decode).
///
/// Opt-in: DS4_FIDELITY_CHECK=1 DS4_GGUF=/path [DS4_FREEGEN_L / _N / DS4_RAW_CAP /
/// DS4_FREEGEN_CHUNK_SIZE]. macOS-only.
#[test]
fn chunk_vs_pertoken_fidelity() {
    if std::env::var("DS4_FIDELITY_CHECK").is_err() {
        eprintln!("DS4_FIDELITY_CHECK unset — skipping chunk_vs_pertoken_fidelity.");
        return;
    }
    let Ok(p) = std::env::var("DS4_GGUF") else {
        eprintln!("DS4_GGUF unset — skipping.");
        return;
    };
    let path = PathBuf::from(&p);
    if !path.is_file() {
        eprintln!("DS4_GGUF not a file — skipping.");
        return;
    }
    let prompt_path = std::env::var("DS4_PROBE_PROMPT").unwrap_or_else(|_| {
        "benchmarks/ds4_msl/upstream/ds4/tests/test-vectors/prompts/long_memory_archive.txt".into()
    });
    let text =
        std::fs::read_to_string(&prompt_path).unwrap_or_else(|e| panic!("read {prompt_path}: {e}"));
    let gguf = ds4_engine::gguf::GgufFile::open(&path).expect("gguf");
    let vocab = ds4_engine::tokenizer::Vocab::from_gguf(&gguf).expect("vocab");
    let full: Vec<i32> = vocab
        .encode(text.trim_end_matches('\n'))
        .into_iter()
        .map(|t| t as i32)
        .collect();
    let l: usize = std::env::var("DS4_FREEGEN_L")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(600);
    let l = l.min(full.len());
    let n_dec: usize = std::env::var("DS4_FREEGEN_N")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(64);
    let raw_cap: u32 = std::env::var("DS4_RAW_CAP")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(128);
    let prompt: Vec<i32> = full[full.len() - l..].to_vec();
    let runner = DecodeRunner::open(&path, raw_cap).expect("DecodeRunner::open");

    // ── ORACLE: per-token prefill, greedy-decode N tokens (the faithful reference) ──
    std::env::remove_var("DS4_PREFILL_CHUNK");
    std::env::set_var("DS4_PREFILL_PERTOKEN", "1");
    let (oracle, ppf) = {
        let mut s = DecodeSession::new(&runner);
        let tpf = std::time::Instant::now();
        s.prefill(&prompt).expect("pertoken prefill");
        let pf = tpf.elapsed().as_secs_f64();
        let mut out: Vec<i32> = Vec::with_capacity(n_dec);
        let mut t = argmax(s.logits());
        out.push(t);
        for _ in 1..n_dec {
            if s.step(t).is_err() {
                break;
            }
            t = argmax(s.logits());
            out.push(t);
        }
        (out, pf)
    };
    std::env::remove_var("DS4_PREFILL_PERTOKEN");

    // ── FORCED side: prefill, then TEACHER-FORCE the oracle sequence; record match ──
    // Default = CHUNK prefill (the path under test). DS4_FIDELITY_FORCED_PERTOKEN=1 makes
    // the forced side ALSO per-token — the CONTROL: RAR must be ~1.0 if decode is
    // deterministic. RAR<1.0 in the control ⇒ the whole metric is GPU-nondeterminism
    // NOISE, not a chunk-vs-per-token divergence.
    let forced_pertoken = std::env::var("DS4_FIDELITY_FORCED_PERTOKEN")
        .ok()
        .as_deref()
        == Some("1");
    let cs = std::env::var("DS4_FREEGEN_CHUNK_SIZE")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(l + 8);
    if forced_pertoken {
        std::env::set_var("DS4_PREFILL_PERTOKEN", "1");
    } else if cs > 0 {
        std::env::set_var("DS4_PREFILL_CHUNK", cs.to_string());
    }
    let (forced, cpf) = {
        let mut s = DecodeSession::new(&runner);
        let tpf = std::time::Instant::now();
        s.prefill(&prompt).expect("chunk prefill");
        let pf = tpf.elapsed().as_secs_f64();
        let mut preds: Vec<i32> = Vec::with_capacity(oracle.len());
        // step 0 uses the prefill logits; then feed the ORACLE token each step.
        if !oracle.is_empty() {
            preds.push(argmax(s.logits()));
            for i in 1..oracle.len() {
                if s.step(oracle[i - 1]).is_err() {
                    break;
                }
                preds.push(argmax(s.logits()));
            }
        }
        (preds, pf)
    };
    std::env::remove_var("DS4_PREFILL_CHUNK");
    std::env::remove_var("DS4_PREFILL_PERTOKEN");

    let n = oracle.len().min(forced.len());
    let matches = (0..n).filter(|&i| oracle[i] == forced[i]).count();
    let rar = matches as f64 / n.max(1) as f64;
    let first_mm = (0..n)
        .find(|&i| oracle[i] != forced[i])
        .map(|i| i as i64)
        .unwrap_or(-1);
    let first_tok_match = n > 0 && oracle[0] == forced[0];
    let odec = vocab
        .decode(
            &oracle[..n.min(12)]
                .iter()
                .map(|&t| t as u32)
                .collect::<Vec<u32>>(),
        )
        .unwrap_or_default();
    let fdec = vocab
        .decode(
            &forced[..n.min(12)]
                .iter()
                .map(|&t| t as u32)
                .collect::<Vec<u32>>(),
        )
        .unwrap_or_default();
    eprintln!("=== TEACHER-FORCED FIDELITY (L={l} n_dec={n_dec} raw_cap={raw_cap} chunk={cs}) ===");
    eprintln!("[FIDELITY] RAR={rar:.3} ({matches}/{n}) first_mismatch={first_mm} first_tok_match={first_tok_match} \
               | prefill pertoken={:.0} chunk={:.0} tok/s", l as f64/ppf.max(1e-9), l as f64/cpf.max(1e-9));
    eprintln!("[ORACLE ] {}", odec.replace('\n', "⏎"));
    eprintln!("[CHUNK-F] {}", fdec.replace('\n', "⏎"));
}
