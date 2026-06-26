//! DSpark speculative-decode A/B — the REAL co-resident harness.
//!
//! Proves the spec-decode driver ([`ds4_metal::dspark_spec_loop`]) is **byte-identical**
//! to non-spec greedy on the REAL target model, with the de-risking split that keeps only
//! ONE model on the GPU:
//!
//!   - TARGET  = `DecodeRunner`/`DecodeSession` on **Metal** (the ~80–100 GB model; the
//!     only GPU resident). The DSpark tap (`arm_dspark_tap`) exposes the layer-40/41/42
//!     residual `main_hidden` for the just-decoded token.
//!   - DRAFTER = `DraftRealWeights` on **CpuDispatcher** (`run_draft_real` → CPU only, no
//!     GPU residency; ~5.6 GB peak, routed experts dequantized on demand).
//!
//! Two runs over the same prompt:
//!   1. REFERENCE — target greedy-decodes `max_tokens` tokens (argmax → feed). Sequence R.
//!   2. SPEC      — re-init the target; greedy-decode WITH speculation: each round drafts
//!      γ tokens on the CPU from the target's `main_hidden` tap, verifies them inline by
//!      teacher-forced target stepping (accept draft k iff it equals the target's argmax
//!      at that position; on the first mismatch feed the target's correction and end the
//!      round). The KV advances naturally via the `feed` of accepted + correction tokens.
//!      Sequence S.
//!
//! GATE: assert `S == R` (byte-identical — spec decode is exact under greedy). Reports
//! identical yes/no, total tokens, mean accepted length per round (the speedup proxy),
//! and the first divergence index if they differ.
//!
//! ## Run it (the human runs THIS — heavy, co-resident, monitored)
//!
//! ```bash
//! export DS4_UPSTREAM_DIR=<repo>/benchmarks/ds4_msl/upstream/ds4
//! export DS4_DSPARK_Q8_GGUF=$HOME/models/dspark_q8.gguf
//! export DS4_DSPARK_BASE_GGUF=$HOME/models/dspark_base.gguf
//! cargo run --release -p ds4_metal --example dspark_spec_ab -- \
//!     --model $HOME/models/ds4flash-q2.gguf \
//!     --prompt "The history of speculative decoding is" \
//!     --max-tokens 48
//! ```
//!
//! Env knobs: `DS4_AB_RAW_CAP` (default 128), `DS4_AB_CONF_THRESHOLD` (default 0 = keep
//! whole γ block). NOT run by `cargo test` — the loop logic is unit-tested with a mock
//! target in `ds4_metal::dspark_spec_loop` (no models, no co-residence).

#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("dspark_spec_ab: Metal target is macOS-only; nothing to run on this platform.");
}

#[cfg(target_os = "macos")]
fn main() -> anyhow::Result<()> {
    macos::run()
}

#[cfg(target_os = "macos")]
mod macos {
    use anyhow::{anyhow, bail, Result};
    use ds4_engine::dspark::DraftRealWeights;
    use ds4_engine::gguf::GgufFile;
    use ds4_metal::decode_runner::{DecodeRunner, DecodeSession};
    use ds4_metal::dspark_spec_loop::{greedy_decode, spec_decode, SpecDrafter, SpecTarget};
    use std::path::PathBuf;
    use std::time::Instant;

    fn argmax(logits: &[f32]) -> i32 {
        let mut best = 0usize;
        for i in 1..logits.len() {
            if logits[i] > logits[best] {
                best = i;
            }
        }
        best as i32
    }

    /// Build the BPE vocab from the GGUF tokenizer metadata and encode `text` (prepends
    /// BOS if declared). Mirrors the existing `spec_decode_real_step` harness.
    fn build_vocab_and_encode(g: &GgufFile, text: &str) -> Result<Vec<i32>> {
        use ds4_engine::gguf::MetaValue;
        use ds4_engine::tokenizer::Vocab;

        let str_array = |key: &str| -> Result<Vec<String>> {
            match g.get_meta(key) {
                Some(MetaValue::Array { values, .. }) => Ok(values
                    .iter()
                    .filter_map(|v| {
                        if let MetaValue::String(s) = v {
                            Some(s.clone())
                        } else {
                            None
                        }
                    })
                    .collect()),
                _ => bail!("GGUF missing string-array metadata: {}", key),
            }
        };
        let tokens = str_array("tokenizer.ggml.tokens")?;
        let merges = str_array("tokenizer.ggml.merges").unwrap_or_default();
        anyhow::ensure!(!tokens.is_empty(), "empty tokenizer.ggml.tokens");

        let vocab = Vocab::new(tokens, merges);
        let mut ids: Vec<i32> = vocab.encode(text).into_iter().map(|t| t as i32).collect();
        if let Some(bos) = g.get_meta("tokenizer.ggml.bos_token_id") {
            let bos_id = match bos {
                MetaValue::U32(v) => Some(*v as i32),
                MetaValue::I32(v) => Some(*v),
                MetaValue::U64(v) => Some(*v as i32),
                _ => None,
            };
            if let Some(b) = bos_id {
                ids.insert(0, b);
            }
        }
        anyhow::ensure!(!ids.is_empty(), "tokenizer produced no tokens for prompt");
        Ok(ids)
    }

    // ── SpecTarget: the real Metal DecodeSession (the only GPU-resident model) ──
    struct MetalTarget<'r> {
        session: DecodeSession<'r>,
    }
    impl<'r> SpecTarget for MetalTarget<'r> {
        fn greedy_next(&self) -> i32 {
            argmax(self.session.logits())
        }
        fn feed(&mut self, tok: i32) -> Result<()> {
            self.session.step(tok)
        }
        fn take_main_hidden(&mut self) -> Option<Vec<f32>> {
            self.session.take_main_hidden()
        }
    }

    // ── SpecDrafter: the real DraftRealWeights on CpuDispatcher (no GPU residency) ──
    struct CpuDrafter {
        real: DraftRealWeights,
    }
    impl SpecDrafter for CpuDrafter {
        fn draft(&self, main_hidden: &[f32], anchor: i32) -> Result<(Vec<i32>, Vec<f32>)> {
            // run_draft_real → run_draft → draft_forward_with(&CpuDispatcher, ...): CPU only.
            // start_pos = 0 per the DSpark S1 simplification (rope angle 0 at step 0).
            let (output_ids, _base_logits, confidence, _n_experts) =
                self.real.run_draft_real(main_hidden, anchor as u32, 0)?;
            let drafts: Vec<i32> = output_ids.iter().map(|&t| t as i32).collect();
            Ok((drafts, confidence))
        }
    }

    fn approx_rss_gb() -> f64 {
        // Best-effort resident set size via mach task_info would need FFI; fall back to a
        // coarse ru_maxrss read (bytes on macOS).
        unsafe {
            let mut ru: libc::rusage = std::mem::zeroed();
            if libc::getrusage(libc::RUSAGE_SELF, &mut ru) == 0 {
                // macOS reports ru_maxrss in BYTES.
                ru.ru_maxrss as f64 / (1024.0 * 1024.0 * 1024.0)
            } else {
                0.0
            }
        }
    }

    pub fn run() -> Result<()> {
        // ── args ──
        let mut model = PathBuf::from("$HOME/models/ds4flash-q2.gguf");
        let mut prompt = String::from("The history of speculative decoding is");
        let mut max_tokens = 48usize;
        let mut args = std::env::args().skip(1);
        while let Some(a) = args.next() {
            match a.as_str() {
                "--model" => {
                    model = PathBuf::from(
                        args.next()
                            .ok_or_else(|| anyhow!("--model needs a value"))?,
                    )
                }
                "--prompt" => {
                    prompt = args
                        .next()
                        .ok_or_else(|| anyhow!("--prompt needs a value"))?
                }
                "--max-tokens" => {
                    max_tokens = args
                        .next()
                        .ok_or_else(|| anyhow!("--max-tokens needs a value"))?
                        .parse()?
                }
                other => bail!("unknown arg: {other}"),
            }
        }
        let module_gguf = std::env::var("DS4_DSPARK_Q8_GGUF")
            .unwrap_or_else(|_| "$HOME/models/dspark_q8.gguf".to_string());
        let base_gguf = std::env::var("DS4_DSPARK_BASE_GGUF")
            .unwrap_or_else(|_| "$HOME/models/dspark_base.gguf".to_string());
        let raw_cap: u32 = std::env::var("DS4_AB_RAW_CAP")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(128);
        let conf_threshold: f32 = std::env::var("DS4_AB_CONF_THRESHOLD")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.0);

        for (label, p) in [
            ("target model", &model),
            ("DSpark module", &PathBuf::from(&module_gguf)),
            ("DSpark base", &PathBuf::from(&base_gguf)),
        ] {
            if !p.is_file() {
                bail!("{label} not found: {} — set the path (--model / DS4_DSPARK_Q8_GGUF / DS4_DSPARK_BASE_GGUF)", p.display());
            }
        }

        eprintln!(
            "dspark_spec_ab: target={}  module={}  base={}",
            model.display(),
            module_gguf,
            base_gguf
        );
        eprintln!("  prompt={prompt:?}  max_tokens={max_tokens}  raw_cap={raw_cap}  conf_threshold={conf_threshold}");

        // ── load the TARGET (Metal) ──
        let t = Instant::now();
        let runner = DecodeRunner::open(&model, raw_cap)?;
        eprintln!(
            "  target loaded in {:.1}s  (approx RSS {:.1} GB)",
            t.elapsed().as_secs_f64(),
            approx_rss_gb()
        );

        // Tokenize the prompt from the TARGET's GGUF tokenizer.
        let gguf = GgufFile::open(&model)?;
        let prompt_ids = build_vocab_and_encode(&gguf, &prompt)?;
        drop(gguf);
        eprintln!("  prompt encoded to {} tokens", prompt_ids.len());

        // ── load the DRAFTER (CPU) ──
        let t = Instant::now();
        let real = DraftRealWeights::load(&module_gguf)?.with_base(&base_gguf)?;
        anyhow::ensure!(real.has_base(), "drafter base embed/head not attached");
        let drafter = CpuDrafter { real };
        eprintln!(
            "  drafter (CPU) loaded in {:.1}s  (approx RSS now {:.1} GB)",
            t.elapsed().as_secs_f64(),
            approx_rss_gb()
        );

        // ── REFERENCE run (no speculation) ──
        let t = Instant::now();
        let mut ref_session = DecodeSession::new(&runner);
        ref_session.prefill(&prompt_ids)?;
        let mut ref_target = MetalTarget {
            session: ref_session,
        };
        let r = greedy_decode(&mut ref_target, max_tokens)?;
        let ref_s = t.elapsed().as_secs_f64();
        eprintln!(
            "  REFERENCE: {} tok in {:.2}s ({:.2} tok/s)",
            r.len(),
            ref_s,
            r.len() as f64 / ref_s.max(1e-9)
        );

        // ── SPEC run (re-init the target on the same prompt) ──
        let t = Instant::now();
        let mut spec_session = DecodeSession::new(&runner);
        spec_session.arm_dspark_tap();
        spec_session.prefill(&prompt_ids)?;
        let mut spec_target = MetalTarget {
            session: spec_session,
        };
        let (s, stats) = spec_decode(
            &mut spec_target,
            &drafter,
            max_tokens,
            conf_threshold,
            usize::MAX,
        )?;
        let spec_s = t.elapsed().as_secs_f64();
        eprintln!(
            "  SPEC:      {} tok in {:.2}s ({:.2} tok/s)  rounds={} mean_accept_len={:.3}",
            s.len(),
            spec_s,
            s.len() as f64 / spec_s.max(1e-9),
            stats.rounds,
            stats.mean_accept_len()
        );

        // ── THE GATE ──
        let identical = s == r;
        let first_div = r.iter().zip(s.iter()).position(|(a, b)| a != b);
        println!("================ DSpark spec-decode A/B ================");
        println!(
            "identical            : {}",
            if identical {
                "YES (byte-identical)"
            } else {
                "NO — DIVERGED"
            }
        );
        println!("total tokens         : {}", r.len());
        println!("rounds               : {}", stats.rounds);
        println!("total accepted drafts: {}", stats.total_accepted);
        println!(
            "mean accept len/round: {:.3}  (speedup proxy)",
            stats.mean_accept_len()
        );
        if let Some(i) = first_div {
            println!(
                "first divergence idx : {i}  (R[{i}]={}, S[{i}]={})",
                r[i], s[i]
            );
        }
        println!("=======================================================");

        if !identical {
            bail!(
                "GATE FAILED: spec sequence S != reference greedy R (first divergence at {:?})",
                first_div
            );
        }
        println!("GATE PASSED: spec decode is byte-identical to non-spec greedy.");
        Ok(())
    }
}
