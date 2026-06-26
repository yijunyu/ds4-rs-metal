//! LOCAL, UNCOMMITTED investigation harness — pure-CPU per-token cost of the ds4-server
//! decode loop (sampling + fault-check + detok). GPU-independent: because decode runs
//! serially on the single Metal thread, this CPU time is added directly to wall-clock
//! per-token latency between llama_decode calls.
//!
//! Run:
//!   cargo run --release -p ds4_server --features llamacpp --example decode_bench -- <model.gguf>

use std::time::Instant;

use ds4_engine::gguf::GgufFile;
use ds4_engine::tokenizer::{StreamingDecoder, Vocab};
use ds4_metal::sampling::{sample, SampleParams, SampleRng};

fn bestof<F: FnMut() -> f64>(reps: usize, mut f: F) -> f64 {
    let mut best = f64::INFINITY;
    for _ in 0..reps {
        let v = f();
        if v < best {
            best = v;
        }
    }
    best
}

fn logits_fault(logits: &[f32]) -> Option<&'static str> {
    if logits.is_empty() {
        return Some("empty");
    }
    if !logits.iter().any(|v| v.is_finite()) {
        return Some("nan");
    }
    if logits.iter().all(|&v| v == 0.0) {
        return Some("zero");
    }
    None
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let model = args.get(1).expect("usage: decode_bench <model.gguf>");

    let gguf = GgufFile::open(std::path::Path::new(model)).expect("gguf open");
    let vocab = Vocab::from_gguf(&gguf).expect("vocab");
    let n_vocab = vocab.n_vocab();
    eprintln!("vocab loaded, n_vocab = {n_vocab}");

    // CHECKSUM mode: sample over many pseudo-random peaked logits with a fixed rng
    // stream; print a checksum of the chosen token IDs. Run with DS4_FAST_SAMPLE=0
    // and =1 and compare to prove bit-identity of the fast path.
    if args.get(2).map(|s| s == "checksum").unwrap_or(false) {
        let p = SampleParams {
            temperature: 1.0,
            top_k: 0,
            top_p: 0.95,
            min_p: 0.0,
        };
        let mut rng = SampleRng::new(12345);
        let mut lg = vec![0.0f32; n_vocab];
        let mut sum: u64 = 0;
        for trial in 0..500u64 {
            // deterministic peaked-ish distribution varying per trial
            // Peaked, real-LLM-like: broad low floor + a sharp cluster near the peak.
            let a = (trial as f32) * 0.01 + 0.3;
            for (i, v) in lg.iter_mut().enumerate() {
                *v = ((i as f32) * 0.000091 + a).sin() * 0.8 - 6.0;
            }
            let peak = (trial as usize * 251) % n_vocab;
            for j in 0..40usize {
                lg[(peak + j * 37) % n_vocab] = 18.0 - j as f32 * 0.35 + (trial % 5) as f32 * 0.1;
            }
            let tok = sample(&lg, &p, &mut rng);
            sum = sum.wrapping_mul(1099511628211).wrapping_add(tok as u64);
        }
        println!(
            "CHECKSUM fast={} => {:016x}",
            std::env::var("DS4_FAST_SAMPLE").unwrap_or_default(),
            sum
        );
        return;
    }

    // Realistic peaked-ish logits distribution.
    let mut logits = vec![0.0f32; n_vocab];
    for (i, l) in logits.iter_mut().enumerate() {
        *l = ((i as f32) * 0.000173).sin() * 3.0;
    }
    logits[123] = 12.0;
    logits[9001] = 11.0;
    logits[50000] = 10.5;

    let default_p = SampleParams {
        temperature: 1.0,
        top_k: 0,
        top_p: 0.95,
        min_p: 0.0,
    };
    let greedy_p = SampleParams {
        temperature: 0.0,
        ..Default::default()
    };
    let topk_p = SampleParams {
        temperature: 1.0,
        top_k: 40,
        top_p: 0.95,
        min_p: 0.0,
    };
    let reps = 100usize;

    let bench = |name: &str, mut body: Box<dyn FnMut()>| -> f64 {
        let us = bestof(30, || {
            let t = Instant::now();
            for _ in 0..reps {
                body();
            }
            t.elapsed().as_secs_f64() * 1e6 / reps as f64
        });
        println!("  {name:<38} {us:8.1} us/tok",);
        us
    };

    println!("\n=== PURE-CPU per-token cost (best-of-30, n_vocab={n_vocab}) ===");
    let l = logits.clone();
    let _tovec = {
        let l2 = l.clone();
        bench(
            "logits clone/to_vec (llamacpp.rs)",
            Box::new(move || {
                std::hint::black_box(l2.clone());
            }),
        )
    };
    let l2 = logits.clone();
    let _fault = bench(
        "logits_fault (2 full scans)",
        Box::new(move || {
            std::hint::black_box(logits_fault(&l2));
        }),
    );
    let l3 = logits.clone();
    let dp = default_p.clone();
    let sdef = bench(
        "sample DEFAULT (tk0,tp.95) SORT",
        Box::new(move || {
            let mut r = SampleRng::new(1);
            std::hint::black_box(sample(&l3, &dp, &mut r));
        }),
    );
    let l4 = logits.clone();
    let gp = greedy_p.clone();
    let sgre = bench(
        "sample greedy (temp0 argmax)",
        Box::new(move || {
            let mut r = SampleRng::new(1);
            std::hint::black_box(sample(&l4, &gp, &mut r));
        }),
    );
    let l5 = logits.clone();
    let tp = topk_p.clone();
    let stopk = bench(
        "sample top_k=40,tp.95",
        Box::new(move || {
            let mut r = SampleRng::new(1);
            std::hint::black_box(sample(&l5, &tp, &mut r));
        }),
    );

    // detok: push one token per call
    let mut detok = StreamingDecoder::new(&vocab);
    let sdet = {
        let us = bestof(30, || {
            let t = Instant::now();
            for i in 0..reps {
                std::hint::black_box(detok.push((100 + i) as u32));
            }
            t.elapsed().as_secs_f64() * 1e6 / reps as f64
        });
        println!("  {:<38} {:8.1} us/tok", "detok push", us);
        us
    };

    println!("\n=== SUMMARY (per-token CPU added to decode wall-clock) ===");
    println!("  DEFAULT serving path (fault+sample_default+detok+tovec):");
    let def_total = _fault + sdef + sdet + _tovec;
    println!(
        "    = {:.1} us/tok  ({:.3} ms/tok)",
        def_total,
        def_total / 1000.0
    );
    println!("  With greedy/top_k sampler instead of default sort:");
    let tk_total = _fault + stopk + sdet + _tovec;
    println!(
        "    top_k=40 : {:.1} us/tok  ({:.3} ms/tok)",
        tk_total,
        tk_total / 1000.0
    );
    let gr_total = _fault + sgre + sdet + _tovec;
    println!(
        "    greedy   : {:.1} us/tok  ({:.3} ms/tok)",
        gr_total,
        gr_total / 1000.0
    );
    println!(
        "  Sampler lever (default sort - top_k40): {:.1} us/tok saved",
        sdef - stopk
    );
    println!(
        "  Sampler lever (default sort - greedy):  {:.1} us/tok saved",
        sdef - sgre
    );

    // --- Sub-attribution of the top_p<1 full-vocab path (temp=1.0) ---
    let temp = 1.0f32;
    let n = n_vocab;
    let t_pass1 = bestof(30, || {
        let t = Instant::now();
        for _ in 0..reps {
            let mut mx = f32::NEG_INFINITY;
            for &v in &logits {
                if v.is_finite() && v > mx {
                    mx = v;
                }
            }
            std::hint::black_box(mx);
        }
        t.elapsed().as_secs_f64() * 1e6 / reps as f64
    });
    let t_build = bestof(30, || {
        let t = Instant::now();
        for _ in 0..reps {
            let mut cand: Vec<(i32, f32)> = Vec::with_capacity(n);
            let mut sum = 0.0f32;
            for (i, &v) in logits.iter().enumerate() {
                if !v.is_finite() {
                    continue;
                }
                let pr = ((v - 12.0) / temp).exp();
                cand.push((i as i32, pr));
                sum += pr;
            }
            std::hint::black_box((cand, sum));
        }
        t.elapsed().as_secs_f64() * 1e6 / reps as f64
    });
    let t_build_sort = bestof(30, || {
        let t = Instant::now();
        for _ in 0..reps {
            let mut cand: Vec<(i32, f32)> = Vec::with_capacity(n);
            for (i, &v) in logits.iter().enumerate() {
                if !v.is_finite() {
                    continue;
                }
                cand.push((i as i32, ((v - 12.0) / temp).exp()));
            }
            cand.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
            std::hint::black_box(&cand[0]);
        }
        t.elapsed().as_secs_f64() * 1e6 / reps as f64
    });
    println!("\n=== top_p<1 sub-attribution (temp=1.0) ===");
    println!("  pass1 max-scan            : {:8.1} us", t_pass1);
    println!("  build cand + exp (no sort): {:8.1} us", t_build);
    println!(
        "  build + SORT              : {:8.1} us   (sort alone ~= {:.1} us)",
        t_build_sort,
        t_build_sort - t_build
    );
}
