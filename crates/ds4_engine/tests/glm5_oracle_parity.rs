//! GLM-5.2 (`glm_moe_dsa`) CPU reference vs mlx-lm oracle — Phase 0 parity gate.
//!
//! Loads the tiny-config oracle dumped from mlx-lm PR #1410
//! (`tests/fixtures/glm5_oracle/`, produced by `dump_oracle.py`), runs the
//! `ds4_engine::glm5_ref` forward on the SAME seeded weights + tokens, and
//! asserts:
//!   - per-layer hidden-state cosine ~ 1.0 (every sub-step),
//!   - indexer top-k index sets match EXACTLY (full AND cross-layer shared),
//!   - router expert selections match EXACTLY,
//!   - final-logit cosine ~ 1.0.
//!
//! The fixtures are a dependency-free flat blob: a little-endian f32/i64 byte
//! file + a JSON index `{name: {dtype, shape, offset, n}}`.

use std::collections::HashMap;
use std::path::PathBuf;

use ds4_engine::glm5_ref::{forward, DefaultsGlm5, Weights};

fn fixtures_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/glm5_oracle")
}

struct Blob {
    bytes: Vec<u8>,
    index: HashMap<String, (String, Vec<usize>, usize, usize)>, // name -> (dtype, shape, offset_bytes, n)
}

impl Blob {
    fn load(stem: &str) -> Self {
        let dir = fixtures_dir();
        let bytes = std::fs::read(dir.join(format!("{stem}.bin"))).unwrap();
        let idx_txt = std::fs::read_to_string(dir.join(format!("{stem}_index.json"))).unwrap();
        let index = parse_index(&idx_txt);
        Blob { bytes, index }
    }

    fn f32(&self, name: &str) -> Vec<f32> {
        let (dt, _shape, off, n) = self.index.get(name).unwrap_or_else(|| panic!("no {name}"));
        assert_eq!(dt, "f32", "{name} is not f32");
        let mut out = Vec::with_capacity(*n);
        for i in 0..*n {
            let b = off + i * 4;
            out.push(f32::from_le_bytes([
                self.bytes[b],
                self.bytes[b + 1],
                self.bytes[b + 2],
                self.bytes[b + 3],
            ]));
        }
        out
    }

    fn i64(&self, name: &str) -> Vec<i64> {
        let (dt, _shape, off, n) = self.index.get(name).unwrap_or_else(|| panic!("no {name}"));
        assert_eq!(dt, "i64", "{name} is not i64");
        let mut out = Vec::with_capacity(*n);
        for i in 0..*n {
            let b = off + i * 8;
            let mut a = [0u8; 8];
            a.copy_from_slice(&self.bytes[b..b + 8]);
            out.push(i64::from_le_bytes(a));
        }
        out
    }

    fn shape(&self, name: &str) -> &Vec<usize> {
        &self.index.get(name).unwrap().1
    }

    fn has(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }
}

/// Minimal JSON object parser for the flat index file (no serde dep).
/// The file is `{ "name": {"dtype": "f32", "shape": [..], "offset": N, "n": N}, ... }`
fn parse_index(s: &str) -> HashMap<String, (String, Vec<usize>, usize, usize)> {
    // Strategy: walk char by char, extracting top-level `"key": { ... }` blocks.
    let mut out = HashMap::new();
    let b = s.as_bytes();
    let mut i = 0;
    // skip to first '{'
    while i < b.len() && b[i] != b'{' {
        i += 1;
    }
    i += 1;
    loop {
        // find next '"' (start of a key) or '}' (end)
        while i < b.len() && b[i] != b'"' && b[i] != b'}' {
            i += 1;
        }
        if i >= b.len() || b[i] == b'}' {
            break;
        }
        // read key
        i += 1;
        let kstart = i;
        while b[i] != b'"' {
            i += 1;
        }
        let key = s[kstart..i].to_string();
        i += 1;
        // find the value object '{'
        while b[i] != b'{' {
            i += 1;
        }
        // find matching '}'
        let mut depth = 0;
        let vstart = i;
        loop {
            if b[i] == b'{' {
                depth += 1;
            } else if b[i] == b'}' {
                depth -= 1;
                if depth == 0 {
                    break;
                }
            }
            i += 1;
        }
        let obj = &s[vstart..=i];
        i += 1;
        out.insert(key, parse_entry(obj));
    }
    out
}

fn parse_entry(obj: &str) -> (String, Vec<usize>, usize, usize) {
    let dtype = extract_str(obj, "dtype");
    let shape = extract_int_array(obj, "shape");
    let offset = extract_int(obj, "offset");
    let n = extract_int(obj, "n");
    (dtype, shape, offset, n)
}

fn extract_str(obj: &str, field: &str) -> String {
    let pat = format!("\"{field}\"");
    let p = obj.find(&pat).unwrap() + pat.len();
    let rest = &obj[p..];
    let q1 = rest.find('"').unwrap() + 1;
    let q2 = rest[q1..].find('"').unwrap();
    rest[q1..q1 + q2].to_string()
}

fn extract_int(obj: &str, field: &str) -> usize {
    let pat = format!("\"{field}\"");
    let p = obj.find(&pat).unwrap() + pat.len();
    let rest = &obj[p..];
    let colon = rest.find(':').unwrap() + 1;
    let tail = &rest[colon..];
    let mut num = String::new();
    for c in tail.chars() {
        if c.is_ascii_digit() {
            num.push(c);
        } else if !num.is_empty() {
            break;
        }
    }
    num.parse().unwrap()
}

fn extract_int_array(obj: &str, field: &str) -> Vec<usize> {
    let pat = format!("\"{field}\"");
    let p = obj.find(&pat).unwrap() + pat.len();
    let rest = &obj[p..];
    let lb = rest.find('[').unwrap();
    let rb = rest.find(']').unwrap();
    rest[lb + 1..rb]
        .split(',')
        .filter_map(|t| t.trim().parse().ok())
        .collect()
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "len mismatch {} vs {}", a.len(), b.len());
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (x, y) in a.iter().zip(b) {
        dot += (*x as f64) * (*y as f64);
        na += (*x as f64) * (*x as f64);
        nb += (*y as f64) * (*y as f64);
    }
    (dot / (na.sqrt() * nb.sqrt() + 1e-30)) as f32
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn glm5_cpu_reference_matches_mlx_oracle() {
    let weights_blob = Blob::load("weights");
    let caps = Blob::load("captures");

    // ---- build Weights from the oracle blob ----
    let mut data = HashMap::new();
    let mut shapes = HashMap::new();
    for name in weights_blob.index.keys() {
        data.insert(name.clone(), weights_blob.f32(name));
        shapes.insert(name.clone(), weights_blob.shape(name).clone());
    }
    let w = Weights { data, shapes };

    // ---- run the reference forward on the tiny config ----
    let cfg = DefaultsGlm5::tiny();
    let tokens = [1usize, 2, 3, 4, 5, 6, 7, 8];
    let (_logits, rust_caps) = forward(&tokens, &cfg, &w);

    // ---- per-layer hidden cos parity ----
    let mut worst_cos = 1.0f32;
    let mut worst_name = String::new();
    let substeps = [
        "input_ln",
        "attn_out",
        "h_after_attn",
        "post_attn_ln",
        "mlp_out",
        "hidden",
    ];
    println!("\n== GLM-5.2 ds4 CPU reference vs mlx-lm oracle (tiny config) ==");
    println!("{:>20}  {:>12}  {:>12}", "tensor", "cos", "max|diff|");

    // embed sanity
    {
        let r = &rust_caps.map["embed"];
        let o = caps.f32("embed");
        let c = cosine(r, o.as_slice());
        println!(
            "{:>20}  {:>12.8}  {:>12.3e}",
            "embed",
            c,
            max_abs_diff(r, &o)
        );
        assert!(c > 0.99999, "embed cos {c}");
    }

    for layer in 0..cfg.num_hidden_layers {
        for ss in substeps {
            let rname = format!("L{layer}.{ss}");
            let oname = format!("L{layer}.{ss}");
            let r = &rust_caps.map[&rname];
            let o = caps.f32(&oname);
            let c = cosine(r, &o);
            let mad = max_abs_diff(r, &o);
            println!("{:>20}  {:>12.8}  {:>12.3e}", rname, c, mad);
            if c < worst_cos {
                worst_cos = c;
                worst_name = rname.clone();
            }
            assert!(c > 0.9999, "{rname} cos {c} (max|diff| {mad})");
        }
    }

    // ---- final norm + logits ----
    {
        let r = &rust_caps.map["final_norm"];
        let o = caps.f32("final_norm");
        let c = cosine(r, &o);
        println!(
            "{:>20}  {:>12.8}  {:>12.3e}",
            "final_norm",
            c,
            max_abs_diff(r, &o)
        );
        assert!(c > 0.9999, "final_norm cos {c}");
    }
    let logit_cos = {
        let r = &rust_caps.map["logits"];
        let o = caps.f32("logits");
        let c = cosine(r, &o);
        println!(
            "{:>20}  {:>12.8}  {:>12.3e}",
            "logits",
            c,
            max_abs_diff(r, &o)
        );
        assert!(c > 0.9999, "logits cos {c}");
        c
    };

    // ---- indexer top-k: exact SET match per query, full AND shared layers ----
    // Oracle topk shape is (1,1,seq,topk). mlx's `argpartition` over the
    // causal-masked scores leaves DON'T-CARE positions (the -inf entries when
    // a query has fewer than `index_topk` causal positions) in arbitrary
    // order; downstream they are re-masked by `sparse_mask & causal`, so they
    // never affect attention (proven by the cos=1.0 hidden states above).
    // The parity-meaningful quantity is therefore the EFFECTIVE selected set =
    // topk ∩ {causal positions t <= s}. We compare those.
    println!(
        "\n-- indexer top-k set match (effective = topk ∩ causal; full=compute, shared=reuse) --"
    );
    let seq = tokens.len();
    for layer in 0..cfg.num_hidden_layers {
        let oname = format!("L{layer}.topk");
        if !caps.has(&oname) {
            continue;
        }
        let otk = caps.i64(&oname); // flat (seq*topk)
        let shape = caps.shape(&oname);
        let topk = *shape.last().unwrap();
        let rtk = rust_caps
            .topk
            .get(&layer)
            .unwrap_or_else(|| panic!("rust missing topk for layer {layer}"));
        let mut all_match = true;
        for s in 0..seq {
            let oset: std::collections::HashSet<usize> = (0..topk)
                .map(|k| otk[s * topk + k] as usize)
                .filter(|&t| t <= s)
                .collect();
            let rset: std::collections::HashSet<usize> =
                rtk[s].iter().copied().filter(|&t| t <= s).collect();
            if oset != rset {
                all_match = false;
                eprintln!(
                    "  L{layer} q{s}: oracle {:?} rust {:?}",
                    {
                        let mut v: Vec<_> = oset.iter().copied().collect();
                        v.sort();
                        v
                    },
                    {
                        let mut v: Vec<_> = rset.iter().copied().collect();
                        v.sort();
                        v
                    }
                );
            }
        }
        let kind = match cfg.indexer_types[layer] {
            ds4_engine::glm5_ref::LayerType::Full => "full",
            ds4_engine::glm5_ref::LayerType::Shared => "shared",
        };
        println!("  L{layer} ({kind:>6}) top-k set match: {all_match}");
        assert!(
            all_match,
            "indexer top-k mismatch at layer {layer} ({kind})"
        );
    }

    // ---- router expert selection: exact set match per token, all MoE layers ----
    println!("\n-- router expert selection set match --");
    for layer in cfg.first_k_dense_replace..cfg.num_hidden_layers {
        let oname = format!("L{layer}.router_inds");
        if !caps.has(&oname) {
            continue;
        }
        let orouter = caps.i64(&oname);
        let shape = caps.shape(&oname);
        let topk = *shape.last().unwrap();
        let rrouter = rust_caps
            .router_inds
            .get(&layer)
            .unwrap_or_else(|| panic!("rust missing router for layer {layer}"));
        let mut all_match = true;
        for s in 0..seq {
            let oset: std::collections::HashSet<usize> =
                (0..topk).map(|k| orouter[s * topk + k] as usize).collect();
            let rset: std::collections::HashSet<usize> = rrouter[s].iter().copied().collect();
            if oset != rset {
                all_match = false;
                eprintln!("  L{layer} tok{s}: oracle {oset:?} rust {rset:?}");
            }
        }
        println!("  L{layer} router selection set match: {all_match}");
        assert!(all_match, "router selection mismatch at layer {layer}");

        // router SCORES (noaux_tc sigmoid + norm + routed_scaling): compare
        // ds4's per-expert weight to the oracle's, matched by expert id, so the
        // sigmoid/normalize/scale math is locked exactly.
        let sname = format!("L{layer}.router_scores");
        if caps.has(&sname) {
            let oscores = caps.f32(&sname); // (seq*topk), aligned with router_inds
            let rinds = &rrouter; // ds4 inds (seq x topk)
            let rscores = &rust_caps.router_scores[&layer];
            let mut worst = 0.0f32;
            for s in 0..seq {
                // oracle expert -> score map for this token
                let mut omap: HashMap<usize, f32> = HashMap::new();
                for k in 0..topk {
                    omap.insert(orouter[s * topk + k] as usize, oscores[s * topk + k]);
                }
                for (k, &e) in rinds[s].iter().enumerate() {
                    let o = *omap.get(&e).expect("oracle missing ds4-selected expert");
                    worst = worst.max((rscores[s][k] - o).abs());
                }
            }
            println!("  L{layer} router score max|diff| {worst:.3e}");
            assert!(
                worst < 1e-4,
                "router score mismatch at layer {layer}: {worst}"
            );
        }
    }

    println!("\n== PARITY OK ==  worst sub-step cos {worst_cos:.8} ({worst_name}); logits cos {logit_cos:.8}\n");
}
