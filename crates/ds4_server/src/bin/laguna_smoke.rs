//! One-shot Laguna decode smoke test: open the gguf on the optimized
//! LagunaDecodeSession, greedily generate tokens with the real laguna chat
//! template, print the sample + tok/s. Drives the session directly (bypasses the
//! GLM prompt builder). Usage: laguna_smoke <model.gguf> [prompt] [max_tokens]

use std::path::Path;
use std::time::Instant;

use ds4_engine::gguf::GgufFile;
use ds4_engine::tokenizer::Vocab;
use ds4_metal::laguna_session::LagunaDecodeSession;
use ds4_server::backend::AnyRunner;

fn argmax(logits: &[f32]) -> i32 {
    let mut bi = 0usize;
    let mut bv = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > bv {
            bv = v;
            bi = i;
        }
    }
    bi as i32
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    // $HOME-relative default (override with argv[1] or DS4_LAGUNA_GGUF): an
    // author-absolute path resolves for nobody else and leaks local layout.
    let default_model = std::env::var("DS4_LAGUNA_GGUF").unwrap_or_else(|_| {
        format!(
            "{}/models/laguna-s-2.1-RoutedQ2_K-Last27Q3_K.gguf",
            std::env::var("HOME").unwrap_or_default()
        )
    });
    let model = args
        .get(1)
        .map(|s| s.as_str())
        .unwrap_or(default_model.as_str());
    let user = args
        .get(2)
        .cloned()
        .unwrap_or_else(|| "The capital of France is".to_string());
    let max_tokens: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(24);

    eprintln!("laguna_smoke: loading {model}");
    let t0 = Instant::now();
    let runner = AnyRunner::open(Path::new(model), 4096, 4096)?;
    let r = match &runner {
        AnyRunner::Laguna(r) => r,
        _ => anyhow::bail!("not a laguna model (wrong AnyRunner variant)"),
    };
    eprintln!(
        "laguna_smoke: opened AnyRunner::Laguna in {:.1}s",
        t0.elapsed().as_secs_f64()
    );

    let gguf = GgufFile::open(Path::new(model))?;
    let vocab = Vocab::from_gguf(&gguf).map_err(|e| anyhow::anyhow!("tokenizer: {e}"))?;

    // DS4_RAW=1 → raw completion (BOS + plain text, no chat wrapping): isolates the
    // forward's LM coherence from the chat template. Else the real laguna chat template.
    let raw = std::env::var("DS4_RAW").map(|v| v != "0").unwrap_or(false);
    let bos = 2i32; // add_bos_token=True, bos_token_id=2
    let prompt_text = if raw {
        user.clone()
    } else {
        format!(
            "<system>\nYou should respond directly without using chain-of-thought reasoning tags.\n</system>\n<user>\n{user}\n</user>\n<assistant>\n"
        )
    };
    let mut prompt: Vec<i32> = vec![bos];
    prompt.extend(vocab.encode(&prompt_text).iter().map(|&t| t as i32));
    eprintln!(
        "laguna_smoke: raw={raw} prompt {} tok (BOS + {:?})",
        prompt.len(),
        prompt_text
    );

    let eos = 2i32;
    let eot = 24i32;

    let mut session = LagunaDecodeSession::new(r);
    if std::env::var("DS4_LAGUNA_PROF").is_ok() {
        session.profile()?;
        return Ok(());
    }
    let t_pre = Instant::now();
    session.prefill(&prompt)?;
    eprintln!(
        "laguna_smoke: prefill {} tok in {:.1}s",
        prompt.len(),
        t_pre.elapsed().as_secs_f64()
    );

    let mut gen_ids: Vec<u32> = Vec::new();
    let t_dec = Instant::now();
    for _ in 0..max_tokens {
        let logits = session.logits();
        // Coherence guard: report first-token stats.
        if gen_ids.is_empty() {
            let any_nan = logits.iter().any(|v| v.is_nan());
            let (mx, mn) = logits
                .iter()
                .fold((f32::MIN, f32::MAX), |(a, b), &v| (a.max(v), b.min(v)));
            eprintln!(
                "laguna_smoke: first-token logits: nan={any_nan} max={mx:.3} min={mn:.3} argmax={}",
                argmax(logits)
            );
        }
        let tok = argmax(logits);
        if tok == eos || tok == eot {
            eprintln!("laguna_smoke: hit stop token {tok}");
            break;
        }
        gen_ids.push(tok as u32);
        session.step(tok)?;
    }
    let dec_s = t_dec.elapsed().as_secs_f64().max(1e-6);
    let text = vocab
        .decode(&gen_ids)
        .unwrap_or_else(|e| format!("<decode err: {e}>"));
    eprintln!(
        "laguna_smoke: {} tok in {:.1}s ({:.2} tok/s)",
        gen_ids.len(),
        dec_s,
        gen_ids.len() as f64 / dec_s
    );
    println!("--- output ---\n{text}");
    Ok(())
}
