// Dequant-stats sanity tool: dequant a tensor by name from a (single) GGUF and
// print min/max/mean/std + first 8 values. Validates dequant routines on real
// quantized tensors (Q4_K/Q6_K from any GGUF).
use std::path::Path;
fn main() -> anyhow::Result<()> {
    let p = std::env::args().nth(1).unwrap();
    let name = std::env::args().nth(2).unwrap();
    let g = ds4_engine::gguf::GgufFile::open(Path::new(&p))?;
    let t = g
        .tensors
        .iter()
        .find(|t| t.name == name)
        .ok_or_else(|| anyhow::anyhow!("no tensor {name}"))?;
    let abs = g.tensor_data_offset + t.offset;
    let bytes = ds4_engine::layer_view::MmapSource::open(Path::new(&p))?;
    let slice = &bytes.as_slice()[abs as usize..(abs + g.tensor_byte_size(t)) as usize];
    let n: usize = t.dims.iter().product::<u64>() as usize;
    let v = ds4_engine::glm5_stream::dequant_blocks(t.ttype, slice, n)?;
    let mn = v.iter().cloned().fold(f32::INFINITY, f32::min);
    let mx = v.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mean = v.iter().sum::<f32>() / n as f32;
    let var = v.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / n as f32;
    println!("{name} {:?} dims={:?} n={n}", t.ttype, t.dims);
    println!(
        "  min={mn:.5} max={mx:.5} mean={mean:.6} std={:.5}",
        var.sqrt()
    );
    println!("  first8={:?}", &v[..8.min(n)]);
    Ok(())
}
