//! Model config + weight loading. Parses the `.safetensors` container directly
//! (8-byte LE header length → JSON header → raw tensor bytes) with `serde_json`,
//! so no `safetensors`/candle crate is needed (the workspace is vendored/offline).
//! bf16/f16→f32 conversion is done inline here.

use serde::Deserialize;
use std::collections::HashMap;
use std::path::Path;

#[derive(Debug, Deserialize)]
pub struct ModelConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub intermediate_size: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f64,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default)]
    pub tie_word_embeddings: bool,
}

fn default_rope_theta() -> f64 {
    10000.0
}

impl ModelConfig {
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }
    pub fn kv_dim(&self) -> usize {
        self.num_key_value_heads * self.head_dim()
    }

    pub fn load(model_dir: &Path) -> anyhow::Result<Self> {
        let path = model_dir.join("config.json");
        let data = std::fs::read_to_string(&path)?;
        Ok(serde_json::from_str(&data)?)
    }
}

/// Weight store backed by safetensors — loads directly from HF cache
pub struct WeightStore {
    tensors: HashMap<String, Vec<f32>>,
    tensors_bf16: HashMap<String, Vec<u16>>,
}

impl WeightStore {
    /// Load all `.safetensors` shards in a directory into f32 (BF16 tensors are
    /// also kept raw for direct GPU upload). Parses the container format by hand:
    /// `[u64 LE header_len][JSON header][raw data]`, tensor bytes at
    /// `data_base + data_offsets[begin..end]` where `data_base = 8 + header_len`.
    pub fn load(model_dir: &Path) -> anyhow::Result<Self> {
        let mut tensors: HashMap<String, Vec<f32>> = HashMap::new();
        let mut tensors_bf16: HashMap<String, Vec<u16>> = HashMap::new();

        let mut st_files: Vec<_> = std::fs::read_dir(model_dir)?
            .filter_map(|e| e.ok())
            .filter(|e| {
                e.path()
                    .extension()
                    .map(|x| x == "safetensors")
                    .unwrap_or(false)
            })
            .collect();
        st_files.sort_by_key(|e| e.file_name());
        anyhow::ensure!(
            !st_files.is_empty(),
            "No .safetensors files found in {}",
            model_dir.display()
        );

        for entry in &st_files {
            let data = std::fs::read(entry.path())?;
            anyhow::ensure!(
                data.len() >= 8,
                "safetensors too small: {}",
                entry.path().display()
            );
            let header_len = u64::from_le_bytes(data[0..8].try_into().unwrap()) as usize;
            anyhow::ensure!(
                8 + header_len <= data.len(),
                "safetensors header overruns file"
            );
            let header: serde_json::Value = serde_json::from_slice(&data[8..8 + header_len])?;
            let obj = header
                .as_object()
                .ok_or_else(|| anyhow::anyhow!("safetensors header is not an object"))?;
            let data_base = 8 + header_len;

            for (name, meta) in obj {
                if name == "__metadata__" {
                    continue;
                }
                let dtype = meta
                    .get("dtype")
                    .and_then(|x| x.as_str())
                    .ok_or_else(|| anyhow::anyhow!("{name}: missing dtype"))?;
                let offs = meta
                    .get("data_offsets")
                    .and_then(|x| x.as_array())
                    .ok_or_else(|| anyhow::anyhow!("{name}: missing data_offsets"))?;
                let (begin, end) = (
                    offs.first().and_then(|x| x.as_u64()).unwrap_or(0) as usize,
                    offs.get(1).and_then(|x| x.as_u64()).unwrap_or(0) as usize,
                );
                anyhow::ensure!(
                    data_base + end <= data.len() && begin <= end,
                    "{name}: data_offsets out of range"
                );
                let raw = &data[data_base + begin..data_base + end];

                let f32_data: Vec<f32> = match dtype {
                    "F32" => {
                        anyhow::ensure!(raw.len() % 4 == 0, "{name}: F32 byte length");
                        raw.chunks_exact(4)
                            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                            .collect()
                    }
                    "BF16" => {
                        anyhow::ensure!(raw.len() % 2 == 0, "{name}: BF16 byte length");
                        let u16s: Vec<u16> = raw
                            .chunks_exact(2)
                            .map(|b| u16::from_le_bytes([b[0], b[1]]))
                            .collect();
                        // Keep raw bf16 for direct GPU upload; also expand to f32.
                        let f = u16s
                            .iter()
                            .map(|&bits| f32::from_bits((bits as u32) << 16))
                            .collect();
                        tensors_bf16.insert(name.clone(), u16s);
                        f
                    }
                    "F16" => {
                        anyhow::ensure!(raw.len() % 2 == 0, "{name}: F16 byte length");
                        raw.chunks_exact(2)
                            .map(|b| half_to_f32(u16::from_le_bytes([b[0], b[1]])))
                            .collect()
                    }
                    other => anyhow::bail!("Unsupported dtype {other} for tensor {name}"),
                };
                tensors.insert(name.clone(), f32_data);
            }
        }

        Ok(WeightStore {
            tensors,
            tensors_bf16,
        })
    }

    pub fn get(&self, name: &str) -> anyhow::Result<&[f32]> {
        self.tensors
            .get(name)
            .map(|v| v.as_slice())
            .ok_or_else(|| anyhow::anyhow!("Weight '{}' not found", name))
    }

    pub fn get_bf16(&self, name: &str) -> anyhow::Result<&[u16]> {
        self.tensors_bf16
            .get(name)
            .map(|v| v.as_slice())
            .ok_or_else(|| anyhow::anyhow!("BF16 weight '{}' not found", name))
    }

    pub fn num_tensors(&self) -> usize {
        self.tensors.len()
    }

    pub fn total_params(&self) -> usize {
        self.tensors.values().map(|v| v.len()).sum()
    }
}

fn half_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let mant = (bits & 0x3ff) as u32;

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign << 31);
        }
        // Denormalized
        let mut e = 0i32;
        let mut m = mant;
        while (m & 0x400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x3ff;
        let f32_exp = (127 - 15 + 1 + e) as u32;
        return f32::from_bits((sign << 31) | (f32_exp << 23) | (m << 13));
    }
    if exp == 31 {
        let f32_mant = mant << 13;
        return f32::from_bits((sign << 31) | (0xff << 23) | f32_mant);
    }
    let f32_exp = exp + 127 - 15;
    f32::from_bits((sign << 31) | (f32_exp << 23) | (mant << 13))
}
