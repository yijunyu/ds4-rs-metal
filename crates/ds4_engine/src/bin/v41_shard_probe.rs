//! Does `ShardedGguf` read a real Unsloth UD-IQ1_S split, and can we dequantize
//! its IQ1_S experts?
//!
//! Stage B of the V4.1-1017 decode KPI needs the model on fast storage, and
//! upstream ships it as five shards while `GgufFile::open` takes one path. The
//! question this answers is whether that gap is a new split reader (weeks) or a
//! resolver change (hours): `ShardedGguf` in `glm5_stream` is already
//! model-agnostic and its dequantizer already claims this exact quant mix, so
//! the cheap test is to point it at the shards and see.
//!
//!     cargo run -p ds4_engine --bin v41_shard_probe -- <dir-or-first-shard>
//!
//! Runs on a PARTIAL download too: it opens whichever shards are present and
//! says so, because waiting 40 minutes to discover a type we cannot decode is
//! the wrong order to find that out in.
use anyhow::{bail, Result};
use ds4_engine::glm5_stream::ShardedGguf;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

fn shards_present(arg: &Path) -> Result<Vec<PathBuf>> {
    let dir = if arg.is_dir() {
        arg.to_path_buf()
    } else {
        arg.parent().unwrap_or(Path::new(".")).to_path_buf()
    };
    let mut v: Vec<PathBuf> = std::fs::read_dir(&dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "gguf"))
        .collect();
    v.sort();
    if v.is_empty() {
        bail!("no .gguf shards under {}", dir.display());
    }
    Ok(v)
}

fn main() -> Result<()> {
    let arg = std::env::args().nth(1).unwrap_or_else(|| {
        format!(
            "{}/models/DeepSeek-V4.1-Flash-1017-UD-IQ1_S",
            std::env::var("HOME").unwrap_or_default()
        )
    });
    let paths = shards_present(Path::new(&arg))?;
    println!("opening {} shard(s):", paths.len());
    for p in &paths {
        let sz = std::fs::metadata(p)?.len();
        println!("  {:>14}  {}", sz, p.file_name().unwrap().to_string_lossy());
    }

    let g = ShardedGguf::open_paths(&paths)?;
    let meta = g.meta_gguf();
    println!("\nShardedGguf::open_paths OK");
    println!("  tensors visible here : {}", g.n_tensors());

    // What the metadata says the WHOLE model has, so a partial read is obvious.
    let declared = meta
        .meta
        .iter()
        .find(|(k, _)| k == "split.tensors.count")
        .map(|(_, v)| format!("{v:?}"))
        .unwrap_or_else(|| "(absent)".into());
    println!("  split.tensors.count  : {declared}");

    let mut layers = BTreeSet::new();
    let mut groups: BTreeMap<String, usize> = BTreeMap::new();
    for name in g.names_containing("") {
        if let Some(rest) = name.strip_prefix("blk.") {
            if let Some((n, _)) = rest.split_once('.') {
                if let Ok(n) = n.parse::<u32>() {
                    layers.insert(n);
                }
            }
        }
        let key = match name.strip_prefix("blk.") {
            Some(rest) => match rest.split_once('.') {
                Some((_, tail)) => format!("blk.N.{tail}"),
                None => name.clone(),
            },
            None => name.clone(),
        };
        *groups.entry(key).or_default() += 1;
    }
    println!(
        "  layers present       : {} ({:?}..={:?})",
        layers.len(),
        layers.iter().next(),
        layers.iter().next_back()
    );
    println!("  distinct groups      : {}", groups.len());

    // The point of the exercise: can the IQ1_S experts actually be decoded from
    // these bytes? Pick the smallest expert tensor present so this stays quick.
    //
    // CAUTION, learned by running it: "smallest expert tensor" is still the whole
    // 384-expert stack for one projection in one layer. blk.0.ffn_down_exps is
    // [2304, 5120, 384] = 4.53e9 elements, so `dequant_name` returns 18.1 GB of
    // f32. That fit on a 128 GiB box with nothing else running and it is NOT what
    // a decode does -- decode dequantizes 6 experts, not 384. Treat this as a
    // one-shot capability proof, not something to run on a loaded machine, and
    // use the per-expert accessor for anything resembling a measurement.
    let mut expert: Option<(String, u64)> = None;
    for name in g.names_containing("_exps.") {
        let n = g.handle(&name).map(|h| h.n_elems()).unwrap_or(0);
        if n > 0 && expert.as_ref().is_none_or(|(_, best)| n < *best) {
            expert = Some((name, n));
        }
    }
    match expert {
        None => println!("\nno *_exps.* tensor in the shards present yet -- rerun when more land"),
        Some((name, n)) => {
            let dims = g.dims_of(&name).map(|d| d.to_vec()).unwrap_or_default();
            let ty = g.handle(&name).map(|h| h.ttype);
            println!("\ndequantizing the smallest expert tensor present:");
            println!("  {name}  dims {dims:?}  type {ty:?}  elems {n}");
            let t = std::time::Instant::now();
            let v = g.dequant_name(&name)?;
            let d = t.elapsed();
            let finite = v.iter().filter(|x| x.is_finite()).count();
            let nonzero = v.iter().filter(|x| **x != 0.0).count();
            let absmax = v.iter().fold(0f32, |m, x| m.max(x.abs()));
            println!("  -> {} f32 in {:.2?}", v.len(), d);
            println!("     finite {finite}/{}  nonzero {nonzero}  absmax {absmax:.6}", v.len());
            // A dequant that returns all zeros, or NaNs, "succeeds" and is useless;
            // these are the two ways this probe can actually fail.
            if finite != v.len() {
                bail!("dequant produced non-finite values: the grid tables or the block layout do not match this file");
            }
            if nonzero == 0 {
                bail!("dequant produced all zeros: it read the wrong bytes or the wrong type");
            }
            println!("\nSTAGE B LOADER VERDICT: ShardedGguf reads this split and decodes its \
                      IQ1_S. The remaining work is to point the V4.1 resolver at it.");
        }
    }
    Ok(())
}
