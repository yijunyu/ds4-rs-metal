//! Engram n-gram memory: row layout, decode, and hashing.
//!
//! V4.1 Flash carries a hash-addressed n-gram table alongside the weights. It
//! is by far the largest thing in the file — two layers of ~384 M rows at 264
//! bytes each, ~203 GiB of a 365 GiB model — and it is never resident. A decode
//! step reads 24 rows per engram layer by index, one 264-byte row at a time.
//!
//! Row layout, from the GGUF's own `engram.encoding = "e4m3_e8m0_32_row264"`:
//! 256 E4M3 value bytes followed by 8 E8M0 scale bytes, one scale per 32
//! values. Grouped, not interleaved.
//!
//! The decode has a step that is easy to leave out and hard to see missing: a
//! scaled value is rounded to BF16 precision with round-to-nearest-even before
//! it reaches the model. Dropping that leaves every value slightly too precise,
//! which no shape or range check notices.

use anyhow::{Context, Result, anyhow, bail};

/// Values per engram row.
pub const ENGRAM_DIM: usize = 256;
/// Bytes per stored row: `ENGRAM_DIM` codes + `ENGRAM_DIM / 32` scales.
pub const ENGRAM_ROW_BYTES: usize = 264;
/// Values sharing one E8M0 scale.
pub const ENGRAM_SCALE_GROUP: usize = 32;
/// Engram-carrying layers in the model.
pub const ENGRAM_LAYERS: usize = 2;
/// Tokens of history that address a row.
pub const ENGRAM_NGRAM: usize = 4;
/// Hash heads.
pub const ENGRAM_HEADS: usize = 8;
/// Rows fetched per engram layer per step.
pub const ENGRAM_COLS: usize = 24;
/// History slot holding no token yet.
pub const ENGRAM_DEAD: i32 = -1;

const _: () = assert!(ENGRAM_ROW_BYTES == ENGRAM_DIM + ENGRAM_DIM / ENGRAM_SCALE_GROUP);

/// One FP8-E4M3FN byte as f32, sign included.
///
/// Same grid as [`crate::attn_dispatch`]'s magnitude table, written over the
/// whole byte so the sign bit is handled in one place: for a non-zero exponent
/// the value is `(8 + mantissa) * 2^(exponent - 10)`, which is the same number
/// as `(1 + mantissa/8) * 2^(exponent - 7)`.
#[inline]
pub fn engram_e4m3(byte: u8) -> f32 {
    let exponent = ((byte >> 3) & 15) as i32;
    let mantissa = (byte & 7) as f32;
    let value = if exponent != 0 {
        (8.0 + mantissa) * exp2i(exponent - 10)
    } else {
        mantissa * exp2i(-9)
    };
    if byte & 128 != 0 { -value } else { value }
}

/// `2^n` for the small exponents this decode uses.
#[inline]
fn exp2i(n: i32) -> f32 {
    f32::from_bits((((n + 127) as u32) & 0xff) << 23)
}

/// Round `x` to BF16 precision, round-to-nearest-even, keeping f32 storage.
///
/// The engram table was produced from BF16 activations, so a decoded value that
/// keeps full f32 mantissa is not the number the model was trained against.
#[inline]
pub fn round_to_bf16(x: f32) -> f32 {
    let bits = x.to_bits();
    f32::from_bits((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff_0000)
}

/// Bytes per row in the IQ4_NL encoding of the same table.
///
/// Unsloth's `UD-IQ1_S` export ships the engram as ONE `per_layer_token_embd`
/// tensor of `[256, 768022850]` in IQ4_NL rather than two `engram_embd` tensors
/// of `[264, N]` in E4M3+E8M0 — and 384,006,168 + 384,016,682 is exactly
/// 768,022,850, so it is the same table concatenated, blk.1's rows then
/// blk.14's. That matters because it is **110.6 GB against 202.8**, which is the
/// difference between an engram that fits a machine's internal disk and one that
/// does not, and the engram is read uncached at 48 random rows a token.
///
/// What that read costs, and the three numbers are not interchangeable because
/// they differ in QUEUE DEPTH as much as in device:
///
///   * external USB, 16 readers wide: **132 ms a token** -- ~6.0 ms a row,
///     where going 16-wide buys only ~2x because the cost is pure latency.
///   * internal NVMe, SERIAL, which is what this reader used to do:
///     **5.15 ms a token** for 6912 bytes.
///   * internal NVMe, 16 readers wide, which is what it does now:
///     **0.82 ms a token**, a 6.2x saving of 4.3 ms.
///
/// So the disk decides whether this is viable at all -- a tenth of a decode step
/// against three tenths of a percent. The full measured sweep, each width's own
/// entropy-seeded ids and both orders, from `engram_read_cost_per_token` in a
/// release build on an M1 Ultra's internal NVMe:
///
/// | readers | 1 | 2 | 4 | 8 | 16 | 32 |
/// |---|---|---|---|---|---|---|
/// | ms a token | 5.15 | 2.67 | 1.50 | 0.95 | **0.82** | 0.88 |
///
/// Near-linear to 8 and flat after 16, which is what a latency-bound queue
/// looks like: the saving is round trips overlapped, not bytes moved, and past
/// 16 the thread a row costs more than the row. 16 is also the reference's own
/// width, and arriving at its ~1.0 ms figure from a different direction is the
/// reason to believe both.
pub const ENGRAM_ROW_BYTES_IQ4NL: usize = 144;

/// The two layers that carry an engram table, in layout order.
///
/// Layout index 0 addresses `blk.1`'s table and index 1 `blk.14`'s. The pairing
/// matters because the primes differ per layer, so swapping them reads real
/// rows from the wrong band of the table.
pub const ENGRAM_LAYER_IDS: [u32; ENGRAM_LAYERS] = [1, 14];

/// Rows the table reader keeps in flight at once, and the reference's own width.
///
/// A row is 144 bytes at a hashed offset, so the cost is one queue round trip
/// and not any quantity of bytes: overlapping the trips is the only thing that
/// moves it. See `ENGRAM_ROW_BYTES_IQ4NL` above for what serial cost measured.
pub const ENGRAM_READERS: usize = 16;

/// The reader width in force, which `DS4_ENGRAM_READERS` overrides.
///
/// Read on every call rather than cached, so one binary can run both arms of an
/// A/B in one process; 1 is exactly the serial reader this replaced. Clamped
/// because a width above the rows asked for only spawns threads with nothing to
/// do, and `read_rows_wide` clamps again against the actual request.
pub fn engram_readers() -> usize {
    std::env::var("DS4_ENGRAM_READERS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|n| *n > 0)
        .unwrap_or(ENGRAM_READERS)
        .clamp(1, 64)
}
/// Values per IQ4_NL block.
pub const IQ4NL_BLOCK: usize = 32;
/// Bytes per IQ4_NL block: an f16 scale plus 32 nibbles in 16 bytes.
pub const IQ4NL_BLOCK_BYTES: usize = 18;

const _: () = assert!(ENGRAM_ROW_BYTES_IQ4NL == ENGRAM_DIM / IQ4NL_BLOCK * IQ4NL_BLOCK_BYTES);

/// The IQ4_NL reconstruction levels, as ggml defines them.
///
/// Copied deliberately rather than imported from `glm5_iq_grids`, which holds
/// the same sixteen values as `KVALUES_IQ4NL_RAW` for the IQ4_XS decoder: a
/// `pub(crate)` table shared between two decoders invites one of them being
/// "tidied" in a way that silently moves the other. The gate on this decoder
/// compares its output against the E4M3 table's, so a divergence here is caught
/// by arithmetic rather than by both copies agreeing.
const IQ4NL_VALUES: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

#[inline]
fn f16_bits(bits: u16) -> f32 {
    crate::layer_view::f16_bits_to_f32(bits)
}

/// Decode one IQ4_NL engram row into `ENGRAM_DIM` f32 values.
///
/// Within each 32-value block the nibble order is ggml's and is NOT the obvious
/// one: byte `j` of the sixteen holds value `j` in its low nibble and value
/// `j + 16` in its high nibble, so the block is two interleaved halves rather
/// than sequential pairs. MEASURED on the real tables, cosine against the same
/// row decoded from the E4M3 export: this order **0.9973**, swapped nibbles
/// 0.054, sequential pairs 0.033, raw nibble with no value table 0.451. Getting
/// it wrong is therefore not subtle in its effect, only in its appearance.
///
/// The BF16 rounding of [`decode_engram_row`] is deliberately NOT applied. That
/// step exists because the E4M3 table stores quantised BF16 activations, so
/// keeping full f32 mantissa there would be more precise than the model ever
/// was. An IQ4_NL reconstruction is `f16_scale * small_int`, a different and
/// coarser approximation of the same original value; rounding it to BF16 would
/// be a second quantisation justified by nothing. If a device gate later shows
/// the kernel needs the two paths bit-comparable, that is the place to decide
/// it, with a measurement rather than by analogy.
pub fn decode_engram_row_iq4nl(raw: &[u8], out: &mut [f32]) -> Result<()> {
    if raw.len() != ENGRAM_ROW_BYTES_IQ4NL {
        bail!(
            "engram IQ4_NL row is {} bytes, expected {ENGRAM_ROW_BYTES_IQ4NL}",
            raw.len()
        );
    }
    if out.len() != ENGRAM_DIM {
        bail!("engram output is {} values, expected {ENGRAM_DIM}", out.len());
    }
    for ib in 0..ENGRAM_DIM / IQ4NL_BLOCK {
        let blk = &raw[ib * IQ4NL_BLOCK_BYTES..(ib + 1) * IQ4NL_BLOCK_BYTES];
        let d = f16_bits(u16::from_le_bytes([blk[0], blk[1]]));
        if !d.is_finite() {
            bail!("engram IQ4_NL block {ib} has a non-finite scale {d}");
        }
        let qs = &blk[2..IQ4NL_BLOCK_BYTES];
        let base = ib * IQ4NL_BLOCK;
        for j in 0..IQ4NL_BLOCK / 2 {
            out[base + j] = d * IQ4NL_VALUES[(qs[j] & 0xf) as usize] as f32;
            out[base + IQ4NL_BLOCK / 2 + j] = d * IQ4NL_VALUES[(qs[j] >> 4) as usize] as f32;
        }
    }
    Ok(())
}

/// Decode one stored row into `ENGRAM_DIM` f32 values.
///
/// Rejects the codings the table never contains rather than letting them
/// through as NaN: code magnitude 127 is E4M3's NaN and scale 255 is E8M0's,
/// and either means the row was not written by the quantiser.
pub fn decode_engram_row(raw: &[u8], out: &mut [f32]) -> Result<()> {
    if raw.len() != ENGRAM_ROW_BYTES {
        bail!(
            "engram row is {} bytes, expected {ENGRAM_ROW_BYTES}",
            raw.len()
        );
    }
    if out.len() != ENGRAM_DIM {
        bail!("engram output is {} values, expected {ENGRAM_DIM}", out.len());
    }
    for j in 0..ENGRAM_DIM {
        let code = raw[j];
        let scale = raw[ENGRAM_DIM + j / ENGRAM_SCALE_GROUP];
        if (code & 127) == 127 || scale == 255 {
            bail!("engram row holds a NaN coding at value {j} (code {code:#04x}, scale {scale})");
        }
        let value = round_to_bf16(engram_e4m3(code) * exp2i(scale as i32 - 127));
        if !value.is_finite() {
            bail!("engram value {j} decoded to {value}");
        }
        out[j] = value;
    }
    Ok(())
}

/// Addressing side of the engram table: the token map and the per-layer hash
/// constants that turn a token history into row indices.
#[derive(Clone, Debug)]
pub struct EngramLayout {
    /// Full vocabulary id -> compressed id. Length is the model's vocab size.
    pub token_map: Vec<u32>,
    pub compressed_vocab_size: u32,
    /// Compressed id standing in for "no token here".
    pub pad_id: u32,
    /// Table row count per layer.
    pub rows: [u32; ENGRAM_LAYERS],
    pub multipliers: [[u64; ENGRAM_NGRAM]; ENGRAM_LAYERS],
    pub primes: [[u32; ENGRAM_COLS]; ENGRAM_LAYERS],
}

/// Rolling token history, newest first. Copying it snapshots the hash state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EngramHistory {
    pub tail: [i32; ENGRAM_NGRAM - 1],
}

impl Default for EngramHistory {
    fn default() -> Self {
        Self { tail: [ENGRAM_DEAD; ENGRAM_NGRAM - 1] }
    }
}

impl EngramHistory {
    /// Forget the prefix. Every n-gram crossing the reset is padded.
    pub fn reset(&mut self) {
        self.tail = [ENGRAM_DEAD; ENGRAM_NGRAM - 1];
    }
}

/// Rows addressed per token: every layer's every column.
pub const ENGRAM_ROWS_PER_TOKEN: usize = ENGRAM_LAYERS * ENGRAM_COLS;

impl EngramLayout {
    /// The hash constants under the names our own exporter writes.
    ///
    /// All three or nothing: a file carrying some of them is a file whose layout we do not
    /// understand, and guessing the rest from one of the other spellings would mix two
    /// conventions in one layout.
    fn hash_constants_native(
        g: &crate::gguf::GgufFile,
    ) -> Option<(Vec<u32>, Vec<u32>, Vec<u64>)> {
        let rows = crate::gguf::meta_u32_array(g, "deepseek41.engram.rows")?;
        let primes = crate::gguf::meta_u32_array(g, "deepseek41.engram.primes")?;
        let mult = crate::gguf::meta_u64_array(g, "deepseek41.engram.multipliers")?;
        Some((rows, primes, mult))
    }

    /// The same constants as the upstream GGUF converter writes them, under `ple.*`.
    ///
    /// It is the same hash, named differently, and it is worth being exact about the
    /// correspondence because a near-miss here produces a layout that validates and hashes
    /// to the wrong rows:
    ///
    /// | ours | upstream |
    /// |---|---|
    /// | `engram.primes` | `ple.head_vocab_sizes` -- one bucket count per (layer, column) |
    /// | `engram.multipliers` | `ple.layer_multipliers` -- one per (layer, n-gram position) |
    /// | `engram.rows` | not stored; it is the extent of each layer's band of the table |
    ///
    /// **`rows` is derived from `ple.head_offsets`, NOT from `sum(primes)`.** The offsets are
    /// the table-absolute start of each column's band, so a layer's row count is the distance
    /// from its first column's start to the end of its last. That keeps `validate`'s
    /// `sum(primes[l]) == rows[l]` a real test of two independently stored arrays. Deriving
    /// `rows` as the sum would make that check agree with itself by construction -- and it is
    /// the one check that catches a transposed layer-major split, so it has to be able to
    /// fail.
    ///
    /// Upstream stores offsets and bucket counts as u64 and rejects a band reaching past
    /// `i32::MAX`, because a row id is an `i32` there; the same bound is enforced here before
    /// narrowing.
    fn hash_constants_ple(
        g: &crate::gguf::GgufFile,
    ) -> Result<(Vec<u32>, Vec<u32>, Vec<u64>)> {
        let primes64 = crate::gguf::meta_u64_array(g, "deepseek41.ple.head_vocab_sizes")
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "no deepseek41.engram.primes and no deepseek41.ple.head_vocab_sizes"
                )
            })?;
        let offsets64 = crate::gguf::meta_u64_array(g, "deepseek41.ple.head_offsets")
            .ok_or_else(|| anyhow::anyhow!("no deepseek41.ple.head_offsets"))?;
        let mult = crate::gguf::meta_u64_array(g, "deepseek41.ple.layer_multipliers")
            .ok_or_else(|| anyhow::anyhow!("no deepseek41.ple.layer_multipliers"))?;

        let want = ENGRAM_LAYERS * ENGRAM_COLS;
        if primes64.len() != want || offsets64.len() != want {
            bail!(
                "ple.head_vocab_sizes/head_offsets have {}/{} entries, expected {want} each",
                primes64.len(),
                offsets64.len()
            );
        }
        let mut primes = Vec::with_capacity(want);
        for (c, (&off, &n)) in offsets64.iter().zip(primes64.iter()).enumerate() {
            if n < 2 || off + n > i32::MAX as u64 {
                bail!("ple head {c}: band [{off}, {off}+{n}) is out of range for an i32 row id");
            }
            primes.push(n as u32);
        }

        let mut rows = Vec::with_capacity(ENGRAM_LAYERS);
        for l in 0..ENGRAM_LAYERS {
            let first = l * ENGRAM_COLS;
            let last = first + ENGRAM_COLS - 1;
            let start = offsets64[first];
            let end = offsets64[last] + primes64[last];
            if end <= start {
                bail!("ple layer {l}: band end {end} is not past its start {start}");
            }
            rows.push((end - start) as u32);
        }
        Ok((rows, primes, mult))
    }

    /// Read the layout out of a model file's metadata.
    ///
    /// The arrays are stored flat and layer-major: `primes` is 48 entries as
    /// `[layer][col]` and `multipliers` 8 as `[layer][ngram]`. Nothing in the
    /// file labels them, so `validate` checks the one invariant that would
    /// catch a wrong split -- see there.
    pub fn from_gguf(g: &crate::gguf::GgufFile) -> Result<Self> {
        let token_map = crate::gguf::meta_u32_array(g, "deepseek41.engram.token_map")
            .ok_or_else(|| anyhow::anyhow!("no deepseek41.engram.token_map"))?;
        // The canonical exports carry `compressed_vocab_size`; the GSQ-RCO
        // Coder pack omits it and lets the token map define the range. The map
        // is the same fact stated exhaustively, so deriving max+1 is not a
        // guess -- `validate` still checks every entry, the pad id and the
        // hash bound against it.
        let compressed_vocab_size =
            crate::gguf::meta_u32(g, &["deepseek41.engram.compressed_vocab_size"])
                .or_else(|| {
                    token_map
                        .iter()
                        .copied()
                        .max()
                        .and_then(|m| m.checked_add(1))
                })
                .ok_or_else(|| anyhow::anyhow!("no engram.compressed_vocab_size and empty token_map"))?;
        // Two spellings for the same field: our exports write `pad_id`, the upstream
        // converter writes `pad_token_id`.
        let pad_id = crate::gguf::meta_u32(
            g,
            &["deepseek41.engram.pad_id", "deepseek41.engram.pad_token_id"],
        )
        .ok_or_else(|| anyhow::anyhow!("no engram.pad_id or engram.pad_token_id"))?;

        let (rows_v, primes_v, mult_v) = match Self::hash_constants_native(g) {
            Some(t) => t,
            None => Self::hash_constants_ple(g)?,
        };

        if rows_v.len() != ENGRAM_LAYERS {
            bail!("engram.rows has {} entries, expected {ENGRAM_LAYERS}", rows_v.len());
        }
        if primes_v.len() != ENGRAM_LAYERS * ENGRAM_COLS {
            bail!(
                "engram.primes has {} entries, expected {}",
                primes_v.len(),
                ENGRAM_LAYERS * ENGRAM_COLS
            );
        }
        if mult_v.len() != ENGRAM_LAYERS * ENGRAM_NGRAM {
            bail!(
                "engram.multipliers has {} entries, expected {}",
                mult_v.len(),
                ENGRAM_LAYERS * ENGRAM_NGRAM
            );
        }

        let mut primes = [[0u32; ENGRAM_COLS]; ENGRAM_LAYERS];
        let mut multipliers = [[0u64; ENGRAM_NGRAM]; ENGRAM_LAYERS];
        for l in 0..ENGRAM_LAYERS {
            primes[l].copy_from_slice(&primes_v[l * ENGRAM_COLS..(l + 1) * ENGRAM_COLS]);
            multipliers[l].copy_from_slice(&mult_v[l * ENGRAM_NGRAM..(l + 1) * ENGRAM_NGRAM]);
        }
        let out = Self {
            token_map,
            compressed_vocab_size,
            pad_id,
            rows: [rows_v[0], rows_v[1]],
            multipliers,
            primes,
        };
        out.validate()?;
        Ok(out)
    }

    /// Check the layout is self-consistent.
    ///
    /// The load-bearing one is `sum(primes[layer]) == rows[layer]`: each column
    /// owns a disjoint prime-sized band of the table and the bands tile it
    /// exactly. That makes it a real check on the flat arrays' layer-major
    /// split -- a transposed read fails it -- and it also proves every row index
    /// this layout can produce is in range, which is why hashing afterwards
    /// needs no bounds test.
    ///
    /// Multipliers must be odd (an even multiplier loses the low bit of every
    /// id) and small enough that `id * multiplier` cannot overflow into the
    /// sign bit.
    pub fn validate(&self) -> Result<()> {
        if self.token_map.is_empty() {
            bail!("engram token_map is empty");
        }
        if self.compressed_vocab_size == 0 || self.compressed_vocab_size > i32::MAX as u32 {
            bail!("engram compressed_vocab_size {} out of range", self.compressed_vocab_size);
        }
        if self.pad_id >= self.compressed_vocab_size {
            bail!("engram pad_id {} >= compressed vocab {}", self.pad_id, self.compressed_vocab_size);
        }
        for (tok, &c) in self.token_map.iter().enumerate() {
            if c >= self.compressed_vocab_size {
                bail!("token_map[{tok}] = {c} >= compressed vocab {}", self.compressed_vocab_size);
            }
        }
        for l in 0..ENGRAM_LAYERS {
            for (j, &m) in self.multipliers[l].iter().enumerate() {
                if m & 1 == 0 {
                    bail!("engram multiplier[{l}][{j}] = {m} is even");
                }
                if m > i64::MAX as u64 / self.compressed_vocab_size as u64 {
                    bail!("engram multiplier[{l}][{j}] = {m} can overflow");
                }
            }
            let mut total: u64 = 0;
            for (c, &prime) in self.primes[l].iter().enumerate() {
                if prime < 2 {
                    bail!("engram prime[{l}][{c}] = {prime} < 2");
                }
                total += prime as u64;
            }
            if total != self.rows[l] as u64 {
                bail!(
                    "engram layer {l}: primes sum to {total} but the table has {} rows",
                    self.rows[l]
                );
            }
        }
        Ok(())
    }

    /// Row indices for `tokens`, advancing `history`.
    ///
    /// Output is `[token][layer][column]`, `ENGRAM_ROWS_PER_TOKEN` per token,
    /// and INCLUDES masked positions -- the caller suppresses engram there
    /// rather than this producing a short result, so the stride stays fixed.
    ///
    /// `mask`, when given, is one byte per token; zero means the position is
    /// masked out and contributes no token to the history.
    pub fn hash(
        &self,
        history: &mut EngramHistory,
        tokens: &[i32],
        mask: Option<&[u8]>,
        rows: &mut [u32],
    ) -> Result<()> {
        if let Some(m) = mask {
            if m.len() != tokens.len() {
                bail!("engram mask is {} bytes for {} tokens", m.len(), tokens.len());
            }
        }
        let want = tokens.len() * ENGRAM_ROWS_PER_TOKEN;
        if rows.len() != want {
            bail!("engram row buffer is {} entries, expected {want}", rows.len());
        }
        for &t in &history.tail {
            if t < ENGRAM_DEAD || (t >= 0 && t as u32 >= self.compressed_vocab_size) {
                bail!("engram history holds {t}, outside the compressed vocab");
            }
        }
        for (i, &t) in tokens.iter().enumerate() {
            if t < 0 || t as usize >= self.token_map.len() {
                bail!("token {i} = {t} is outside the vocabulary");
            }
        }

        let mut w = 0usize;
        for (i, &tok) in tokens.iter().enumerate() {
            let current = if mask.is_some_and(|m| m[i] == 0) {
                ENGRAM_DEAD
            } else {
                self.token_map[tok as usize] as i32
            };

            // Build the n-gram newest-first. `blocked` is STICKY: once a dead
            // slot is reached everything older is padded too, so a prefix that
            // has not filled up yet cannot alias a real n-gram by reusing
            // whatever happens to sit in the older slots.
            let mut ids = [0u32; ENGRAM_NGRAM];
            let mut blocked = false;
            for j in 0..ENGRAM_NGRAM {
                let id = if j == 0 { current } else { history.tail[j - 1] };
                blocked |= id == ENGRAM_DEAD;
                ids[j] = if blocked { self.pad_id } else { id as u32 };
            }

            for l in 0..ENGRAM_LAYERS {
                let mut hash = (ids[0] as u64).wrapping_mul(self.multipliers[l][0]);
                let mut offset: u32 = 0;
                for j in 1..ENGRAM_NGRAM {
                    hash ^= (ids[j] as u64).wrapping_mul(self.multipliers[l][j]);
                    // Every head in this step shares the one hash; they differ
                    // only by modulus and by which band of the table they
                    // address.
                    for head in 0..ENGRAM_HEADS {
                        let col = (j - 1) * ENGRAM_HEADS + head;
                        let prime = self.primes[l][col];
                        rows[w] = (hash % prime as u64) as u32 + offset;
                        w += 1;
                        offset += prime;
                    }
                }
            }

            for j in (1..ENGRAM_NGRAM - 1).rev() {
                history.tail[j] = history.tail[j - 1];
            }
            history.tail[0] = current;
        }
        debug_assert_eq!(w, want);
        Ok(())
    }
}


/// An open engram table: one file descriptor dedicated to row reads.
///
/// **Deliberately NOT an mmap and not the model's Metal view.** The table is
/// ~101 GiB per layer and every read is a cold random row, so letting it through
/// the page cache would evict resident weights to cache bytes that are never
/// read twice. On macOS the descriptor is opened with `F_NOCACHE` and
/// `F_RDAHEAD(0)` for exactly that reason -- and it is also why a throughput
/// number measured on this path must come from a cold fd, since a cached read
/// reports the cache's bandwidth and not the device's.
/// Which on-disk encoding a table's rows are in.
///
/// Two exports of V4.1-1017 carry the same engram two ways, and the difference
/// is not cosmetic: 264 bytes a row against 144, which is 202.8 GB against
/// 110.6 and therefore whether the table fits a fast disk at all. Both decode to
/// the same `ENGRAM_DIM` values -- measured, cosine 0.9972 to 0.9975 on probe
/// rows with norms within 0.1%.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EngramEncoding {
    /// `engram.encoding = "e4m3_e8m0_32_row264"`: 256 E4M3 codes then 8 E8M0
    /// scales. What the reference reads and what our own export carries.
    E4m3E8m0Row264,
    /// IQ4_NL, 8 blocks of 32 at 18 bytes. What Unsloth's `UD-IQ1_S` carries, as
    /// one concatenated `per_layer_token_embd` tensor rather than two.
    Iq4nlRow144,
}

impl EngramEncoding {
    /// The encoding a table of this ggml type is in, so the FILE decides and not
    /// the caller.
    ///
    /// MEASURED, and the reason this exists rather than trusting an argument:
    /// the extent check in `open_with_encoding` cannot catch a wrong encoding.
    /// Opening Unsloth's IQ4_NL table as 264-byte rows asks for
    /// 384,006,168 x 264 = 101,377,629,312 bytes of a 110,595,290,592-byte
    /// shard, which FITS -- so the open succeeds and every row decoded from it
    /// is garbage with a plausible magnitude. A size check cannot distinguish
    /// encodings whose product happens to fit; only the declared type can.
    pub fn for_type(ty: crate::gguf::GgmlType) -> Result<Self> {
        match ty {
            crate::gguf::GgmlType::I8 => Ok(Self::E4m3E8m0Row264),
            crate::gguf::GgmlType::IQ4_NL => Ok(Self::Iq4nlRow144),
            other => bail!(
                "an engram table of type {other:?} has no known row layout; the \
                 encodings this reads are I8 (e4m3_e8m0_32_row264) and IQ4_NL"
            ),
        }
    }

    pub fn row_bytes(self) -> usize {
        match self {
            Self::E4m3E8m0Row264 => ENGRAM_ROW_BYTES,
            Self::Iq4nlRow144 => ENGRAM_ROW_BYTES_IQ4NL,
        }
    }

    pub fn decode_row(self, raw: &[u8], out: &mut [f32]) -> Result<()> {
        match self {
            Self::E4m3E8m0Row264 => decode_engram_row(raw, out),
            Self::Iq4nlRow144 => decode_engram_row_iq4nl(raw, out),
        }
    }
}

pub struct EngramTable {
    file: std::fs::File,
    offset: u64,
    rows: u32,
    encoding: EngramEncoding,
    /// Runs of rows this table's reader has executed, one per reader.
    ///
    /// This exists so a width A/B has an observable that is a FACT ABOUT THE
    /// RUN rather than a recomputation of the split: a width that silently
    /// collapsed to one reader would otherwise pass a bit-identity gate while
    /// proving nothing, and an identity gate is exactly the shape of test that
    /// cannot notice. Counted inside the reader itself, so it counts runs that
    /// really ran. Per table rather than per process, because a process-global
    /// counter is moved by every other table in the process -- including, as
    /// this first did, the test harness's own parallel tests.
    reader_runs: std::sync::atomic::AtomicU64,
}

impl EngramTable {
    /// Open `path` as a table of `rows` rows beginning at `offset`, in the
    /// reference's 264-byte encoding.
    ///
    /// Checks the extent lies inside the file, so a row index validated against
    /// `rows` can never read past the end.
    pub fn open(path: &std::path::Path, offset: u64, rows: u32) -> Result<Self> {
        Self::open_with_encoding(path, offset, rows, EngramEncoding::E4m3E8m0Row264)
    }

    /// Open a table whose rows are in `encoding`.
    ///
    /// `offset` is how the concatenated IQ4_NL export is handled without any row
    /// arithmetic: Unsloth ships blk.1's 384,006,168 rows followed by blk.14's
    /// 384,016,682 in ONE tensor, so layer 14's table is the same file opened at
    /// `data_offset + 384_006_168 * 144`. A hashed row index stays in
    /// `[0, rows)` for its own layer either way, which is what the bound check
    /// below relies on.
    pub fn open_with_encoding(
        path: &std::path::Path,
        offset: u64,
        rows: u32,
        encoding: EngramEncoding,
    ) -> Result<Self> {
        if rows == 0 {
            bail!("engram table has no rows");
        }
        let bytes = rows as u64 * encoding.row_bytes() as u64;
        if offset > i64::MAX as u64 || bytes > i64::MAX as u64 - offset {
            bail!("engram table extent {offset}+{bytes} is not addressable");
        }
        let file = std::fs::File::open(path)?;
        let meta = file.metadata()?;
        if !meta.is_file() {
            bail!("engram table {} is not a regular file", path.display());
        }
        if offset + bytes > meta.len() {
            bail!(
                "engram table wants {} bytes at {offset} but {} is {} bytes",
                bytes,
                path.display(),
                meta.len()
            );
        }
        let t = Self { file, offset, rows, encoding, reader_runs: Default::default() };
        t.set_uncached()?;
        Ok(t)
    }

    /// Take the descriptor out of the page cache and turn read-ahead off.
    ///
    /// Read-ahead is worse than useless here: rows are hashed, so the bytes
    /// after one row are not the next row wanted.
    #[cfg(target_os = "macos")]
    fn set_uncached(&self) -> Result<()> {
        use std::os::unix::io::AsRawFd;
        let fd = self.file.as_raw_fd();
        // SAFETY: fd is owned by self.file and both commands take an int arg.
        unsafe {
            if libc::fcntl(fd, libc::F_NOCACHE, 1) != 0 {
                bail!("F_NOCACHE on the engram table: {}", std::io::Error::last_os_error());
            }
            if libc::fcntl(fd, libc::F_RDAHEAD, 0) != 0 {
                bail!("F_RDAHEAD on the engram table: {}", std::io::Error::last_os_error());
            }
        }
        Ok(())
    }

    #[cfg(not(target_os = "macos"))]
    fn set_uncached(&self) -> Result<()> {
        // POSIX has no per-descriptor equivalent; posix_fadvise(RANDOM) is the
        // closest and is advisory. Left to the caller's io scheduler.
        Ok(())
    }

    /// Rows in the table.
    pub fn rows(&self) -> u32 {
        self.rows
    }

    /// Reader runs this table has executed. See the field's own note for why
    /// this is counted at all.
    pub fn reader_runs(&self) -> u64 {
        self.reader_runs.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Read one row's raw bytes, retrying short and interrupted reads.
    pub fn read_row_raw(&self, row: u32, into: &mut [u8]) -> Result<()> {
        if row >= self.rows {
            bail!("engram row {row} is past the table's {} rows", self.rows);
        }
        let row_bytes = self.encoding.row_bytes();
        if into.len() != row_bytes {
            bail!(
                "engram row buffer is {} bytes, expected {row_bytes} for {:?}",
                into.len(),
                self.encoding
            );
        }
        use std::os::unix::fs::FileExt;
        let base = self.offset + row as u64 * row_bytes as u64;
        let mut done = 0usize;
        while done < row_bytes {
            match self.file.read_at(&mut into[done..], base + done as u64) {
                Ok(0) => bail!("engram row {row} hit EOF after {done} bytes"),
                Ok(n) => done += n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e.into()),
            }
        }
        Ok(())
    }

    /// The encoding this table's rows are in.
    pub fn encoding(&self) -> EngramEncoding {
        self.encoding
    }

    /// Read and decode one row into `ENGRAM_DIM` f32 values.
    ///
    /// The scratch buffer is sized to the WIDER of the two encodings and then
    /// sliced, so a stack array cannot silently be too small for whichever
    /// encoding this table turns out to hold.
    pub fn read_row(&self, row: u32, out: &mut [f32]) -> Result<()> {
        let row_bytes = self.encoding.row_bytes();
        let mut raw = [0u8; ENGRAM_ROW_BYTES];
        debug_assert!(row_bytes <= raw.len());
        self.read_row_raw(row, &mut raw[..row_bytes])?;
        self.encoding.decode_row(&raw[..row_bytes], out)
    }

    /// Read and decode `rows` in order into `out`, which is `[row][ENGRAM_DIM]`.
    ///
    /// Issued `engram_readers()` rows wide. Temporary storage is one row PER
    /// READER, independent of how many rows are asked for -- the table must
    /// never be staged whole.
    pub fn read_rows(&self, rows: &[u32], out: &mut [f32]) -> Result<()> {
        self.read_rows_wide(rows, out, engram_readers())
    }

    /// `read_rows` with the queue depth named, which is how the two arms are
    /// compared: `width` 1 is the serial reader this started as.
    ///
    /// The split is contiguous rather than interleaved, so each reader owns one
    /// run of `rows` and one run of `out` and no two threads touch the same
    /// bytes. Row order in `out` is therefore the request's order whatever the
    /// width, which is what makes the widths bit-comparable.
    pub fn read_rows_wide(&self, rows: &[u32], out: &mut [f32], width: usize) -> Result<()> {
        let want = rows.len() * ENGRAM_DIM;
        if out.len() != want {
            bail!("engram output is {} values, expected {want}", out.len());
        }
        // Validate every index first, so a bad request writes nothing -- and
        // before any thread starts, so a bad request cannot have half of it in
        // flight while the other half is being refused.
        for (i, &r) in rows.iter().enumerate() {
            if r >= self.rows {
                bail!("engram row request {i} = {r} is past the table's {} rows", self.rows);
            }
        }
        if rows.is_empty() {
            return Ok(());
        }
        let width = width.clamp(1, rows.len());
        if width == 1 {
            return self.read_run(rows, out);
        }
        // Ceil-divided, so `width` runs cover the rows and the last run is the
        // short one. 48 rows 16 wide is 3 rows a reader.
        let per = rows.len().div_ceil(width);
        let results: Vec<Result<()>> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(width);
            let mut ids = rows;
            let mut rest = out;
            while !ids.is_empty() {
                let n = per.min(ids.len());
                let (my_ids, next_ids) = ids.split_at(n);
                let (my_out, next_out) = rest.split_at_mut(n * ENGRAM_DIM);
                ids = next_ids;
                rest = next_out;
                handles.push(s.spawn(move || self.read_run(my_ids, my_out)));
            }
            handles
                .into_iter()
                .map(|h| h.join().unwrap_or_else(|_| Err(anyhow!("an engram reader panicked"))))
                .collect()
        });
        // Every reader is joined before the first error is returned, so no read
        // is still in flight against `out` when this call hands it back.
        for r in results {
            r?;
        }
        Ok(())
    }

    /// One reader's contiguous run of rows.
    ///
    /// The scratch is sized to the wider encoding and sliced to this table's,
    /// so it stays a stack array while still being correct for a 144-byte
    /// IQ4_NL table. Decoding through `self.encoding` rather than calling
    /// `decode_engram_row` directly is the whole point: the direct call was
    /// right while there was only one encoding and silently wrong the moment
    /// there were two.
    fn read_run(&self, rows: &[u32], out: &mut [f32]) -> Result<()> {
        self.reader_runs.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let row_bytes = self.encoding.row_bytes();
        let mut raw = [0u8; ENGRAM_ROW_BYTES];
        debug_assert!(row_bytes <= raw.len());
        for (i, &r) in rows.iter().enumerate() {
            self.read_row_raw(r, &mut raw[..row_bytes])?;
            self.encoding.decode_row(
                &raw[..row_bytes],
                &mut out[i * ENGRAM_DIM..(i + 1) * ENGRAM_DIM],
            )?;
        }
        Ok(())
    }
}

/// Where a decode step gets its engram rows.
///
/// A step cannot compute its own rows from its own token: the n-gram hash reads
/// a rolling history of the tokens BEFORE it, so whatever owns that history has
/// to own the read. This is that owner, behind a trait because an export can
/// ship the table without the addressing that reaches it, and a step must not
/// be able to tell the difference.
pub trait EngramRows {
    /// Rows for `token` at the next position, `[engram layer][ENGRAM_COLS * ENGRAM_DIM]`.
    ///
    /// **Called exactly once per position, in order.** The history advances
    /// inside this call, so calling it twice for one token consumes a position
    /// and skipping a call shifts every row after it. That is not a style note:
    /// a shift of one is precisely the defect that made our `pre` tap read a
    /// layer's output as the next layer's input, and it was invisible in the
    /// values because every value was individually correct.
    fn rows_for(&mut self, token: i32) -> Result<&[Vec<f32>]>;
}

/// Reads the engram rows for each token off the table as the step asks for them.
///
/// Owns the layout, both layers' descriptors, the rolling history and the
/// output buffers, so a decode loop needs nothing but the token. The read is
/// `engram_readers()` rows wide -- see `ENGRAM_ROW_BYTES_IQ4NL` for what that
/// is worth -- and goes through the uncached descriptors, so a step's engram
/// cost is 0.82 ms rather than 5.15 and no engram byte displaces a weight.
pub struct EngramReader {
    layout: EngramLayout,
    tables: Vec<EngramTable>,
    history: EngramHistory,
    /// `ENGRAM_ROWS_PER_TOKEN` indices for the position being read.
    ids: Vec<u32>,
    /// `[layer][ENGRAM_COLS * ENGRAM_DIM]`, reused every position.
    rows: Vec<Vec<f32>>,
    positions: u64,
}

impl EngramReader {
    /// Build over tables already opened, in layout order: index 0 is the first
    /// engram layer's table, index 1 the second.
    ///
    /// Checks each table's row count against the layout's, because that is the
    /// one way the two can be paired wrongly and still work: a hashed index is
    /// reduced modulo the layout's primes, so against a table opened over the
    /// WRONG layer's extent every read is in bounds and every row is the wrong
    /// row. `v41_iq1s_engram_layout` demonstrates exactly that failure.
    pub fn from_tables(layout: EngramLayout, tables: Vec<EngramTable>) -> Result<Self> {
        layout.validate()?;
        if tables.len() != ENGRAM_LAYERS {
            bail!("engram reader wants {ENGRAM_LAYERS} tables, got {}", tables.len());
        }
        for (i, t) in tables.iter().enumerate() {
            if t.rows() != layout.rows[i] {
                bail!(
                    "engram table {i} holds {} rows but the layout addresses {} -- \
                     the table is over the wrong layer's extent",
                    t.rows(),
                    layout.rows[i]
                );
            }
        }
        Ok(Self {
            layout,
            tables,
            history: EngramHistory::default(),
            ids: vec![0u32; ENGRAM_ROWS_PER_TOKEN],
            rows: vec![vec![0.0f32; ENGRAM_COLS * ENGRAM_DIM]; ENGRAM_LAYERS],
            positions: 0,
        })
    }

    /// Open over an export that ships the engram as two `engram_embd` tensors,
    /// which is the reference's own layout and carries the addressing metadata.
    pub fn open_single(g: &crate::gguf::GgufFile, path: &std::path::Path) -> Result<Self> {
        let layout = EngramLayout::from_gguf(g)?;
        let mut tables = Vec::with_capacity(ENGRAM_LAYERS);
        for (i, layer) in ENGRAM_LAYER_IDS.iter().enumerate() {
            let name = format!("blk.{layer}.engram_embd.weight");
            let t = g
                .tensors
                .iter()
                .find(|t| t.name == name)
                .with_context(|| format!("{name} is absent, so layer {layer} has no table"))?;
            let rows = t.dims[1] as u32;
            if rows != layout.rows[i] {
                bail!(
                    "{name} has {rows} rows but the metadata addresses {} of them",
                    layout.rows[i]
                );
            }
            tables.push(EngramTable::open(path, g.tensor_data_offset + t.offset, rows)?);
        }
        Self::from_tables(layout, tables)
    }

    /// Open over a split export that ships the engram as ONE concatenated
    /// `per_layer_token_embd` tensor and omits the addressing metadata.
    ///
    /// `layout` therefore has to come from an export that does carry it. That is
    /// sound because the layout is a property of the MODEL and not of the file:
    /// `v41_iq1s_engram_layout` shows the donor's per-layer row counts sum to
    /// this tensor's exact row count, and that the rows agree value by value.
    /// The second layer's table is the same file opened at the first layer's
    /// extent, so no row arithmetic is needed anywhere else.
    pub fn open_sharded(
        g: &crate::glm5_stream::ShardedGguf,
        paths: &[std::path::PathBuf],
        layout: EngramLayout,
    ) -> Result<Self> {
        let h = g
            .handle("per_layer_token_embd.weight")
            .context("this export has no per_layer_token_embd.weight")?;
        let encoding = EngramEncoding::for_type(h.ttype)?;
        let row_bytes = encoding.row_bytes() as u64;
        let path = paths
            .get(h.shard)
            .with_context(|| format!("the engram tensor names shard {}, which is absent", h.shard))?;
        let mut tables = Vec::with_capacity(ENGRAM_LAYERS);
        for i in 0..ENGRAM_LAYERS {
            let start: u64 = (0..i).map(|j| layout.rows[j] as u64).sum::<u64>() * row_bytes;
            tables.push(EngramTable::open_with_encoding(
                path,
                h.abs_offset + start,
                layout.rows[i],
                encoding,
            )?);
        }
        Self::from_tables(layout, tables)
    }

    /// Forget the prefix. Every n-gram crossing the reset is padded, which is
    /// what a fresh sequence wants and what a continued one must NOT do.
    pub fn reset(&mut self) {
        self.history.reset();
        self.positions = 0;
    }

    /// Positions read since the last reset, which a caller can check against
    /// its own position counter to catch a missed or doubled call.
    pub fn positions(&self) -> u64 {
        self.positions
    }

    /// Reader runs executed across both tables, for an A/B on the width.
    pub fn reader_runs(&self) -> u64 {
        self.tables.iter().map(|t| t.reader_runs()).sum()
    }

    /// The addressing in force.
    pub fn layout(&self) -> &EngramLayout {
        &self.layout
    }
}

impl EngramRows for EngramReader {
    fn rows_for(&mut self, token: i32) -> Result<&[Vec<f32>]> {
        // One token at a time against the carried history, which the batch call
        // does per token anyway -- `engram_streaming_equals_batch` is the gate
        // that says so, because "it is the same loop" is an argument about the
        // code and not a measurement of it.
        self.layout.hash(&mut self.history, &[token], None, &mut self.ids)?;
        let (tables, rows, ids) = (&self.tables, &mut self.rows, &self.ids);
        for (i, t) in tables.iter().enumerate() {
            let from = i * ENGRAM_COLS;
            t.read_rows(&ids[from..from + ENGRAM_COLS], &mut rows[i])?;
        }
        self.positions += 1;
        Ok(&self.rows)
    }
}

/// Rows hashed and read somewhere else, replayed a position at a time.
///
/// Its caller is the split export's walk on a machine with no donor: UD-IQ1_S
/// ships the engram table but omits the addressing metadata that reaches a row,
/// so without a donor export there is no engram to read and the walk proceeds
/// with zero rows, loudly. Zero rows are NOT the same answer as no engram
/// stage -- `engram_add` normalises the residual whatever it adds -- so the
/// stage still has to run, and something still has to supply the rows.
///
/// It keeps the token sequence the rows were built from and checks each call
/// against it, so a caller that drifts out of step gets an error instead of a
/// plausible row from the wrong position. Without that check this adapter is
/// exactly the shift-by-one hazard `EngramRows::rows_for` warns about, with
/// nothing able to notice: every row it hands back is a real row.
pub struct PrecomputedRows {
    tokens: Vec<i32>,
    rows: Vec<Vec<Vec<f32>>>,
    at: usize,
}

impl PrecomputedRows {
    pub fn new(tokens: Vec<i32>, rows: Vec<Vec<Vec<f32>>>) -> Result<Self> {
        if tokens.len() != rows.len() {
            bail!("{} tokens against {} positions of rows", tokens.len(), rows.len());
        }
        for (p, r) in rows.iter().enumerate() {
            if r.len() != ENGRAM_LAYERS {
                bail!("position {p} has {} layers of rows, expected {ENGRAM_LAYERS}", r.len());
            }
            for (l, v) in r.iter().enumerate() {
                if v.len() != ENGRAM_COLS * ENGRAM_DIM {
                    bail!(
                        "position {p} layer {l} has {} values, expected {}",
                        v.len(),
                        ENGRAM_COLS * ENGRAM_DIM
                    );
                }
            }
        }
        Ok(Self { tokens, rows, at: 0 })
    }

    /// Zero rows for every one of `tokens`: the engram stage runs and adds
    /// nothing, which is what an export without addressing metadata leaves.
    pub fn zeros(tokens: Vec<i32>) -> Result<Self> {
        let rows = tokens
            .iter()
            .map(|_| vec![vec![0.0f32; ENGRAM_COLS * ENGRAM_DIM]; ENGRAM_LAYERS])
            .collect();
        Self::new(tokens, rows)
    }
}

impl EngramRows for PrecomputedRows {
    fn rows_for(&mut self, token: i32) -> Result<&[Vec<f32>]> {
        let i = self.at;
        if i >= self.rows.len() {
            bail!("asked for engram position {i} of {}", self.rows.len());
        }
        if self.tokens[i] != token {
            bail!(
                "engram position {i} was computed for token {} but the step is at {token} -- \
                 the replay is out of step with the walk",
                self.tokens[i]
            );
        }
        self.at += 1;
        Ok(&self.rows[i])
    }
}

#[cfg(test)]
mod tests {

    /// `ple.head_vocab_sizes` from DeepSeek-V4.1-Flash-1017-UD-IQ1_S, all 48 of them.
    const REAL_PRIMES: [u64; 48] = [
        16000057, 16000079, 16000081, 16000097, 16000121, 16000129,
        16000133, 16000183, 16000189, 16000207, 16000211, 16000253,
        16000277, 16000289, 16000307, 16000321, 16000339, 16000381,
        16000393, 16000399, 16000403, 16000409, 16000447, 16000463,
        16000477, 16000487, 16000499, 16000507, 16000511, 16000573,
        16000609, 16000627, 16000667, 16000669, 16000693, 16000697,
        16000711, 16000729, 16000759, 16000769, 16000781, 16000799,
        16000813, 16000819, 16000841, 16000877, 16000879, 16000889,
    ];
    /// `ple.layer_multipliers` from the same file. All odd, as `validate` requires.
    const REAL_MULTS: [u64; 8] = [
        76632096046245, 4839876093313, 35959672319349, 73987337458391,
        67716810739261, 51510806800915, 30921347202721, 82619226485591,
    ];

    fn u64_array(v: &[u64]) -> crate::gguf::MetaValue {
        crate::gguf::MetaValue::Array {
            elem_type: crate::gguf::GgufType::U64,
            len: v.len() as u64,
            values: v.iter().copied().map(crate::gguf::MetaValue::U64).collect(),
        }
    }

    /// Metadata in the UPSTREAM spelling: `ple.*` constants, `engram.pad_token_id`, and no
    /// `engram.rows` anywhere. `offsets` is passed in so a test can plant an inconsistency.
    fn ple_meta(primes: &[u64], offsets: &[u64]) -> crate::gguf::GgufFile {
        let token_map: Vec<crate::gguf::MetaValue> =
            (0..8u32).map(crate::gguf::MetaValue::U32).collect();
        let meta: Vec<(String, crate::gguf::MetaValue)> = vec![
            ("general.architecture".into(), crate::gguf::MetaValue::String("deepseek41".into())),
            (
                "deepseek41.engram.token_map".into(),
                crate::gguf::MetaValue::Array {
                    elem_type: crate::gguf::GgufType::U32,
                    len: token_map.len() as u64,
                    values: token_map,
                },
            ),
            ("deepseek41.engram.compressed_vocab_size".into(), crate::gguf::MetaValue::U32(8)),
            ("deepseek41.engram.pad_token_id".into(), crate::gguf::MetaValue::U32(2)),
            ("deepseek41.ple.head_vocab_sizes".into(), u64_array(primes)),
            ("deepseek41.ple.head_offsets".into(), u64_array(offsets)),
            ("deepseek41.ple.layer_multipliers".into(), u64_array(&REAL_MULTS)),
        ];
        crate::gguf::GgufFile {
            version: 3,
            n_tensors: 0,
            n_meta_kv: meta.len() as u64,
            meta,
            tensors: vec![],
            tensor_table_offset: 0,
            tensor_data_offset: 0,
            file_size: 0,
        }
    }

    fn cumulative(primes: &[u64]) -> Vec<u64> {
        let mut out = Vec::with_capacity(primes.len());
        let mut at = 0u64;
        for &p in primes {
            out.push(at);
            at += p;
        }
        out
    }

    /// A file written in the upstream spelling loads, and the row counts it derives are the
    /// ones the real table has.
    ///
    /// 384,006,168 and 384,016,682 are not invented for this test: they are the two values
    /// our own exporter writes into `engram.rows`, and they sum to 768,022,850, which is the
    /// row count of `per_layer_token_embd.weight` in the upstream file. Three independent
    /// sources agreeing is what makes this an equivalence and not a guess.
    #[test]
    fn the_upstream_ple_spelling_yields_our_row_counts() {
        let offsets = cumulative(&REAL_PRIMES);
        let layout = EngramLayout::from_gguf(&ple_meta(&REAL_PRIMES, &offsets))
            .expect("ple metadata should load");
        assert_eq!(layout.rows, [384_006_168, 384_016_682]);
        assert_eq!(
            layout.rows.iter().map(|&r| r as u64).sum::<u64>(),
            768_022_850,
            "the two layer bands must tile the real table exactly"
        );
        assert_eq!(layout.primes[0][0], 16_000_057);
        assert_eq!(layout.primes[1][0], 16_000_477);
        assert_eq!(layout.multipliers[0][0], 76_632_096_046_245);
        assert_eq!(layout.pad_id, 2, "pad_token_id must be read as pad_id");
    }

    /// The `sum(primes) == rows` check must still be able to FAIL.
    ///
    /// This is the point of deriving `rows` from `head_offsets` rather than from the primes
    /// themselves. If `rows` were the sum, `validate` would be comparing a number with
    /// itself and could never refuse anything -- the shape of a check that cannot fail. Here
    /// one column's band is widened in the offsets only, so the two arrays disagree, and the
    /// loader must say so.
    #[test]
    fn a_row_count_disagreeing_with_the_primes_is_refused() {
        let mut offsets = cumulative(&REAL_PRIMES);
        for o in offsets.iter_mut().skip(1) {
            *o += 64; // every band starts late: the layer extent no longer equals sum(primes)
        }
        let err = EngramLayout::from_gguf(&ple_meta(&REAL_PRIMES, &offsets))
            .expect_err("offsets inconsistent with primes must be refused");
        let msg = err.to_string();
        assert!(
            msg.contains("rows") || msg.contains("prime"),
            "refusal should name the inconsistency, got: {msg}"
        );
    }

    /// The real upstream export loads, when one is on this machine.
    ///
    /// Ignored by default because it needs a 217 GiB download; the metadata it reads lives
    /// entirely in shard 1, which is ~5.8 MB, so point this at that shard rather than the
    /// whole set:
    ///
    /// ```text
    /// DS4_ENGRAM_PLE_GGUF=$HOME/models/DeepSeek-V4.1-Flash-1017-UD-IQ1_S/\
    ///   DeepSeek-V4.1-Flash-1017-UD-IQ1_S-00001-of-00005.gguf \
    ///   cargo test -p ds4_engine --lib the_real_unsloth_export_loads -- --ignored --nocapture
    /// ```
    ///
    /// The synthetic tests above pin the arithmetic; this one pins the KEY NAMES against a
    /// file nobody here wrote, which is the part a fixture cannot check.
    #[test]
    #[ignore = "needs a real UD-IQ1_S shard; set DS4_ENGRAM_PLE_GGUF"]
    fn the_real_unsloth_export_loads() {
        let Ok(path) = std::env::var("DS4_ENGRAM_PLE_GGUF") else {
            panic!("set DS4_ENGRAM_PLE_GGUF to a DeepSeek-V4.1-Flash-1017 shard-1 path");
        };
        let g = crate::gguf::GgufFile::open(std::path::Path::new(&path)).expect("open shard");
        assert!(
            crate::gguf::meta_u32_array(&g, "deepseek41.engram.rows").is_none(),
            "this fixture is only meaningful on a file WITHOUT our native engram.rows"
        );
        let layout = EngramLayout::from_gguf(&g).expect("real ple metadata should load");
        println!(
            "rows={:?} sum={} primes[0][0]={} pad_id={}",
            layout.rows,
            layout.rows.iter().map(|&r| r as u64).sum::<u64>(),
            layout.primes[0][0],
            layout.pad_id
        );
        assert_eq!(layout.rows, [384_006_168, 384_016_682]);
        assert_eq!(layout.token_map.len(), 129_280);
    }

    /// The whole 5-shard set opens, and the table is found across the split.
    ///
    /// This is the piece a single-shard test cannot reach: the hash constants live in shard 1
    /// and `per_layer_token_embd.weight` lives alone in shard 5, so the loader has to carry a
    /// layout read from one file to a tensor held in another. Metadata and headers only --
    /// `ShardedGguf::open` mmaps lazily, so nothing here faults 217 GiB in. It deliberately
    /// does NOT run a decode: this box is shared and a large resident run has wedged it
    /// before.
    ///
    /// ```text
    /// DS4_ENGRAM_PLE_SHARDS=$HOME/models/DeepSeek-V4.1-Flash-1017-UD-IQ1_S/\
    ///   DeepSeek-V4.1-Flash-1017-UD-IQ1_S-00001-of-00005.gguf \
    ///   cargo test -p ds4_engine --lib the_real_shard_set_exposes_the_table \
    ///     -- --ignored --nocapture
    /// ```
    #[test]
    #[ignore = "needs the full UD-IQ1_S shard set; set DS4_ENGRAM_PLE_SHARDS"]
    fn the_real_shard_set_exposes_the_table() {
        let Ok(path) = std::env::var("DS4_ENGRAM_PLE_SHARDS") else {
            panic!("set DS4_ENGRAM_PLE_SHARDS to shard 1 of a DeepSeek-V4.1-Flash-1017 set");
        };
        let g = crate::glm5_stream::ShardedGguf::open(std::path::Path::new(&path))
            .expect("the 5-shard set should open from shard 1");

        // The layout comes from the metadata-only shard.
        let layout = EngramLayout::from_gguf(g.meta_gguf()).expect("ple layout from shard 1");
        assert_eq!(layout.rows, [384_006_168, 384_016_682]);

        // The table lives in another shard entirely, and its row count must be the one the
        // layout's two bands tile.
        let dims = g
            .dims_of("per_layer_token_embd.weight")
            .expect("the engram table must be reachable across the split");
        let table_rows: u64 = layout.rows.iter().map(|&r| r as u64).sum();
        println!("table dims={dims:?} layout tiles {table_rows} rows, {} tensors", g.n_tensors());
        assert_eq!(dims[0], 256, "engram row width");
        assert!(
            dims[1] >= table_rows,
            "table has {} rows, too few for the layout's {table_rows}",
            dims[1]
        );

        // The per-layer projections are ordinary weights, but they must exist for exactly the
        // layers the layout names -- ENGRAM_LAYER_IDS is [1, 14] and the file agrees.
        for il in ENGRAM_LAYER_IDS {
            for t in ["engram_kv", "engram_gate"] {
                let name = format!("blk.{il}.{t}.weight");
                assert!(g.contains(&name), "missing {name}");
            }
        }
        assert!(
            g.names_containing("engram_kv").len() == ENGRAM_LAYERS,
            "exactly {ENGRAM_LAYERS} engram layers should carry a kv projection"
        );
    }

    /// Real rows, read at indices the real hash produced, from the real table.
    ///
    /// This is the test that makes the derived `rows` load-bearing rather than decorative.
    /// `EngramReader::open_sharded` places layer *i*'s band at
    /// `sum(rows[0..i]) * row_bytes` into the tensor, so `rows[0]` decides the BYTE OFFSET
    /// where layer 1's table begins. Get it wrong and layer 1 reads real-looking rows from
    /// the wrong place -- every value individually plausible, the whole band shifted. Shape
    /// and range checks cannot see that; only reading at a true index can.
    ///
    /// Cheap and cache-neutral by construction: `EngramTable` opens its own descriptor with
    /// `F_NOCACHE` and `F_RDAHEAD(0)`, so these reads are a few KB and evict nobody's
    /// resident weights. Still no decode of the model.
    ///
    /// ```text
    /// DS4_ENGRAM_PLE_SHARDS=<shard 1 path> \
    ///   cargo test -p ds4_engine --lib real_rows_decode_at_hashed_indices \
    ///     -- --ignored --nocapture
    /// ```
    #[test]
    #[ignore = "needs the full UD-IQ1_S shard set; set DS4_ENGRAM_PLE_SHARDS"]
    fn real_rows_decode_at_hashed_indices() {
        let Ok(first) = std::env::var("DS4_ENGRAM_PLE_SHARDS") else {
            panic!("set DS4_ENGRAM_PLE_SHARDS to shard 1 of a DeepSeek-V4.1-Flash-1017 set");
        };
        let first = std::path::PathBuf::from(first);
        let g = crate::glm5_stream::ShardedGguf::open(&first).expect("open shard set");
        let layout = EngramLayout::from_gguf(g.meta_gguf()).expect("ple layout");

        // Same discovery the reader uses, so the shard indices line up.
        let paths = crate::glm5_stream::discover_shards(&first).expect("discover shards");
        let mut reader = EngramReader::open_sharded(&g, &paths, layout.clone())
            .expect("the sharded engram reader should open");

        // A short real-ish sequence. The history advances once per call, in order.
        let mut seen_nonzero = false;
        for (step, tok) in [1i32, 2, 3, 5, 8].into_iter().enumerate() {
            let rows = reader.rows_for(tok).expect("rows for token");
            assert_eq!(rows.len(), ENGRAM_LAYERS, "one row set per engram layer");
            for (l, r) in rows.iter().enumerate() {
                assert_eq!(
                    r.len(),
                    ENGRAM_COLS * ENGRAM_DIM,
                    "layer {l} row width at step {step}"
                );
                assert!(
                    r.iter().all(|v| v.is_finite()),
                    "layer {l} step {step} decoded a non-finite value"
                );
                // IQ4_NL rows are small-magnitude embeddings; a band read at a wrong offset
                // tends to land on quantized MoE weights, which decode far outside this.
                let max = r.iter().fold(0f32, |a, &v| a.max(v.abs()));
                assert!(max < 64.0, "layer {l} step {step} max |v| = {max}, implausible");
                seen_nonzero |= max > 0.0;
            }
        }
        assert!(seen_nonzero, "every row decoded to all zeros, which is not a table read");

        // The band boundary itself: the last row layer 0 can address must read, and one past
        // it must be refused rather than silently spilling into layer 1's band.
        let t0 = EngramTable::open_with_encoding(
            &paths[g.handle("per_layer_token_embd.weight").unwrap().shard],
            g.handle("per_layer_token_embd.weight").unwrap().abs_offset,
            layout.rows[0],
            EngramEncoding::Iq4nlRow144,
        )
        .expect("open layer 0 band");
        let mut out = vec![0f32; ENGRAM_DIM];
        t0.read_row(layout.rows[0] - 1, &mut out)
            .expect("the last row of layer 0 must be readable");
        assert!(out.iter().all(|v| v.is_finite()));
        assert!(
            t0.read_row(layout.rows[0], &mut out).is_err(),
            "one row past layer 0's band must be refused, not spill into layer 1"
        );
        println!(
            "ok: {} layers x {} cols x {} dim, bands {:?}",
            ENGRAM_LAYERS, ENGRAM_COLS, ENGRAM_DIM, layout.rows
        );
    }

    /// Our own spelling still wins when both are present, and a file with neither is refused
    /// by a message naming both.
    #[test]
    fn neither_spelling_present_names_both_in_the_refusal() {
        let offsets = cumulative(&REAL_PRIMES);
        let mut g = ple_meta(&REAL_PRIMES, &offsets);
        g.meta.retain(|(k, _)| !k.contains(".ple."));
        let err = EngramLayout::from_gguf(&g).expect_err("no hash constants at all must fail");
        let msg = err.to_string();
        assert!(
            msg.contains("engram.primes") && msg.contains("ple.head_vocab_sizes"),
            "the refusal should name both spellings, got: {msg}"
        );
    }
    use super::*;

    /// A row of zero codes decodes to zeros whatever the scale.
    #[test]
    fn zero_codes_decode_to_zero() {
        let mut raw = [0u8; ENGRAM_ROW_BYTES];
        raw[ENGRAM_DIM..].fill(120);
        let mut out = [1.0f32; ENGRAM_DIM];
        decode_engram_row(&raw, &mut out).unwrap();
        assert!(out.iter().all(|&v| v == 0.0), "{:?}", &out[..8]);
    }

    /// The E4M3 grid matches the magnitude table the attention path already
    /// uses, so the two decoders cannot drift apart silently.
    #[test]
    fn e4m3_matches_the_attention_grid() {
        for i in 0..127u8 {
            let mine = engram_e4m3(i);
            // (1 + mant/8) * 2^(exp-7), the attention spelling.
            let exp = ((i >> 3) & 15) as i32;
            let mant = (i & 7) as f32;
            let theirs = if exp == 0 {
                mant * 0.001_953_125
            } else {
                (1.0 + mant * 0.125) * 2f32.powi(exp - 7)
            };
            assert_eq!(mine, theirs, "code {i}");
            assert_eq!(engram_e4m3(i | 128), -theirs, "code {} (negative)", i | 128);
        }
    }

    /// The BF16 rounding step is applied, and it is round-to-nearest-EVEN.
    ///
    /// This is the step a reimplementation drops. A decoded value that keeps
    /// its full f32 mantissa is within tolerance of the right answer on every
    /// magnitude check, so only a bit-level assertion catches its absence.
    #[test]
    fn decode_rounds_to_bf16_not_to_full_f32() {
        // BF16 keeps the upper 16 bits, so the tie is lower-half == 0x8000 --
        // NOT 0x4000, which is only a quarter of the way and rounds down under
        // every rule. Both directions of nearest-even, and both are cases where
        // truncation gives a different answer than the reference:
        //   0x3f81_8000  tie, upper 0x3f81 is ODD  -> up to 0x3f82 (trunc: 0x3f81)
        //   0x3f80_8000  tie, upper 0x3f80 is EVEN -> down to 0x3f80
        assert_eq!(round_to_bf16(f32::from_bits(0x3f81_8000)).to_bits(), 0x3f82_0000);
        assert_eq!(round_to_bf16(f32::from_bits(0x3f80_8000)).to_bits(), 0x3f80_0000);
        // either side of the tie goes the ordinary way
        assert_eq!(round_to_bf16(f32::from_bits(0x3f80_4000)).to_bits(), 0x3f80_0000);
        assert_eq!(round_to_bf16(f32::from_bits(0x3f80_c000)).to_bits(), 0x3f81_0000);
        // and a value needing no rounding is untouched
        assert_eq!(round_to_bf16(1.0).to_bits(), 1.0f32.to_bits());

        // End to end: every decoded value must already be a BF16 number.
        let mut raw = [0u8; ENGRAM_ROW_BYTES];
        for (j, b) in raw[..ENGRAM_DIM].iter_mut().enumerate() {
            *b = (j % 120) as u8;
        }
        raw[ENGRAM_DIM..].fill(130);
        let mut out = [0.0f32; ENGRAM_DIM];
        decode_engram_row(&raw, &mut out).unwrap();
        for (j, v) in out.iter().enumerate() {
            assert_eq!(v.to_bits() & 0xffff, 0, "value {j} = {v} kept f32 mantissa bits");
        }
    }

    /// Each scale covers exactly 32 values, so bumping one scale moves one
    /// contiguous group of 32 and nothing else.
    #[test]
    fn one_scale_covers_thirty_two_values() {
        let mut raw = [0u8; ENGRAM_ROW_BYTES];
        raw[..ENGRAM_DIM].fill(0x38); // 1.0
        raw[ENGRAM_DIM..].fill(127); // 2^0
        let mut base = [0.0f32; ENGRAM_DIM];
        decode_engram_row(&raw, &mut base).unwrap();
        assert!(base.iter().all(|&v| v == 1.0));

        raw[ENGRAM_DIM + 3] = 128; // 2^1 over values 96..128
        let mut bumped = [0.0f32; ENGRAM_DIM];
        decode_engram_row(&raw, &mut bumped).unwrap();
        for j in 0..ENGRAM_DIM {
            let want = if (96..128).contains(&j) { 2.0 } else { 1.0 };
            assert_eq!(bumped[j], want, "value {j}");
        }
    }

    /// NaN codings are refused rather than propagated.
    #[test]
    fn nan_codings_are_refused() {
        let mut raw = [0u8; ENGRAM_ROW_BYTES];
        raw[ENGRAM_DIM..].fill(127);
        raw[5] = 127;
        let mut out = [0.0f32; ENGRAM_DIM];
        assert!(decode_engram_row(&raw, &mut out).is_err(), "code 127 is E4M3 NaN");
        raw[5] = 255;
        assert!(decode_engram_row(&raw, &mut out).is_err(), "code 255 is -NaN");

        let mut raw2 = [0u8; ENGRAM_ROW_BYTES];
        raw2[ENGRAM_DIM..].fill(127);
        raw2[ENGRAM_DIM + 1] = 255;
        assert!(decode_engram_row(&raw2, &mut out).is_err(), "scale 255 is E8M0 NaN");
    }


    /// A layout whose primes tile each layer's table exactly, for hash tests.
    fn toy_layout() -> EngramLayout {
        let mut primes = [[0u32; ENGRAM_COLS]; ENGRAM_LAYERS];
        // 24 distinct small primes per layer; the two layers differ so a
        // layer mix-up is visible.
        const P: [u32; 24] = [
            2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79,
            83, 89,
        ];
        const Q: [u32; 24] = [
            97, 101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173, 179,
            181, 191, 193, 197, 199, 211, 223,
        ];
        primes[0] = P;
        primes[1] = Q;
        let rows = [P.iter().sum::<u32>(), Q.iter().sum::<u32>()];
        EngramLayout {
            token_map: (0..64u32).map(|t| t % 16).collect(),
            compressed_vocab_size: 16,
            pad_id: 2,
            rows,
            // Odd, distinct, and inside the validator's overflow bound:
            // i64::MAX / compressed_vocab_size, which is ~2^59 for a vocab of
            // 16. The 64-bit mixing constants do NOT fit here -- the real file's
            // multipliers are smaller because its compressed vocab is 99092.
            multipliers: [
                [0x0123_4567_89ab_cdef, 0x0234_5678_9abc_def1, 0x0345_6789_abcd_ef03, 0x0456_789a_bcde_f005],
                [0x0567_89ab_cdef_0007, 0x0678_9abc_def0_1009, 0x0789_abcd_ef01_200b, 0x079a_bcde_f012_300d],
            ],
            primes,
        }
    }

    /// Every row a layout can produce lands inside its own layer's table, and
    /// each column owns a disjoint band. This is what the prime-sum invariant
    /// buys, so hashing needs no per-row bounds check.
    #[test]
    fn rows_stay_inside_each_layers_table() {
        let l = toy_layout();
        l.validate().unwrap();
        let tokens: Vec<i32> = (0..40).collect();
        let mut rows = vec![0u32; tokens.len() * ENGRAM_ROWS_PER_TOKEN];
        let mut h = EngramHistory::default();
        l.hash(&mut h, &tokens, None, &mut rows).unwrap();

        for (t, chunk) in rows.chunks(ENGRAM_ROWS_PER_TOKEN).enumerate() {
            for layer in 0..ENGRAM_LAYERS {
                let mut offset = 0u32;
                for col in 0..ENGRAM_COLS {
                    let prime = l.primes[layer][col];
                    let r = chunk[layer * ENGRAM_COLS + col];
                    assert!(
                        r >= offset && r < offset + prime,
                        "token {t} layer {layer} col {col}: row {r} outside band [{offset}, {})",
                        offset + prime
                    );
                    assert!(r < l.rows[layer], "row {r} past layer {layer} table");
                    offset += prime;
                }
                assert_eq!(offset, l.rows[layer], "bands must tile the table");
            }
        }
    }

    /// `blocked` is sticky: with a cold history only the newest slot is real,
    /// and everything older pads -- so a 1-token prefix cannot hash like a
    /// 4-token one that happens to share its newest token.
    #[test]
    fn a_cold_history_pads_everything_older() {
        let l = toy_layout();
        let mut cold = EngramHistory::default();
        let mut a = vec![0u32; ENGRAM_ROWS_PER_TOKEN];
        l.hash(&mut cold, &[7], None, &mut a).unwrap();

        // Same newest token, but a WARM history: must hash differently.
        let mut warm = EngramHistory { tail: [1, 2, 3] };
        let mut b = vec![0u32; ENGRAM_ROWS_PER_TOKEN];
        l.hash(&mut warm, &[7], None, &mut b).unwrap();
        assert_ne!(a, b, "history must participate in the hash");

        // And an explicitly all-pad history reproduces the cold result, which
        // is what "sticky" means: the dead slots became pad_id, not garbage.
        let pad = l.pad_id as i32;
        let mut padded = EngramHistory { tail: [pad, pad, pad] };
        let mut c = vec![0u32; ENGRAM_ROWS_PER_TOKEN];
        l.hash(&mut padded, &[7], None, &mut c).unwrap();
        assert_eq!(a, c, "dead slots must hash as pad_id");
    }

    /// The history shifts newest-first, so the same 4-gram reached by different
    /// routes gives the same rows.
    #[test]
    fn history_advances_newest_first() {
        let l = toy_layout();
        let mut stepwise = EngramHistory::default();
        let mut sink = vec![0u32; 3 * ENGRAM_ROWS_PER_TOKEN];
        l.hash(&mut stepwise, &[5, 6, 7], None, &mut sink).unwrap();
        // After 5,6,7 the tail is newest-first 7,6,5.
        assert_eq!(stepwise.tail, [l.token_map[7] as i32, l.token_map[6] as i32, l.token_map[5] as i32]);

        let mut one_shot = EngramHistory::default();
        let mut all = vec![0u32; 4 * ENGRAM_ROWS_PER_TOKEN];
        l.hash(&mut one_shot, &[5, 6, 7, 8], None, &mut all).unwrap();
        let mut tail_only = vec![0u32; ENGRAM_ROWS_PER_TOKEN];
        l.hash(&mut stepwise, &[8], None, &mut tail_only).unwrap();
        assert_eq!(
            &all[3 * ENGRAM_ROWS_PER_TOKEN..],
            &tail_only[..],
            "hashing in one call or three must agree on the 4th token"
        );
    }

    /// A masked position contributes nothing to the history, and still emits a
    /// full stride of rows so the caller's indexing does not shift.
    #[test]
    fn a_masked_position_keeps_the_stride_and_kills_the_ngram() {
        let l = toy_layout();
        let mut h = EngramHistory::default();
        let tokens = [5i32, 6, 7, 8];
        let mask = [1u8, 0, 1, 1];
        let mut rows = vec![0u32; tokens.len() * ENGRAM_ROWS_PER_TOKEN];
        l.hash(&mut h, &tokens, Some(&mask), &mut rows).unwrap();
        assert_eq!(rows.len(), tokens.len() * ENGRAM_ROWS_PER_TOKEN);
        // Token 1 was masked, so it entered the history as DEAD and then aged
        // like any other slot. After 4 tokens the tail is newest-first
        // [8, 7, DEAD] -- the dead slot has reached position 2, and every
        // n-gram that still reaches it is padded from there back.
        assert_eq!(
            h.tail,
            [l.token_map[8] as i32, l.token_map[7] as i32, ENGRAM_DEAD],
            "the masked position ages through the history as dead"
        );

        // The masked position's own rows are the all-pad n-gram: current is
        // DEAD, so sticky blocking pads every slot.
        let mut pad_only = EngramHistory::default();
        let mut expect = vec![0u32; ENGRAM_ROWS_PER_TOKEN];
        let pad = l.pad_id as i32;
        pad_only.tail = [pad, pad, pad];
        l.hash(&mut pad_only, &[l.pad_id as i32], None, &mut expect).unwrap();
        assert_eq!(
            &rows[ENGRAM_ROWS_PER_TOKEN..2 * ENGRAM_ROWS_PER_TOKEN],
            &expect[..],
            "a masked position hashes as the all-pad n-gram"
        );
    }

    /// The prime-sum invariant is what catches a wrong read of the flat arrays.
    /// A layer-transposed split does not tile the table and must be refused.
    #[test]
    fn a_transposed_prime_split_is_refused() {
        let good = toy_layout();
        good.validate().unwrap();

        let mut bad = good.clone();
        let (a, b) = (bad.primes[0][0], bad.primes[1][0]);
        bad.primes[0][0] = b;
        bad.primes[1][0] = a;
        assert!(
            bad.validate().is_err(),
            "moving a prime between layers breaks the tiling and must be caught"
        );

        let mut even = good.clone();
        even.multipliers[0][2] += 1; // make it even
        assert!(even.validate().is_err(), "an even multiplier must be refused");

        let mut small = good.clone();
        small.primes[1][5] = 1;
        assert!(small.validate().is_err(), "a prime below 2 must be refused");

        let mut oob = good.clone();
        oob.token_map[3] = oob.compressed_vocab_size;
        assert!(oob.validate().is_err(), "a token_map entry past the compressed vocab");
    }

    /// Out-of-range input is refused rather than indexing past the map.
    #[test]
    fn hash_refuses_bad_input() {
        let l = toy_layout();
        let mut h = EngramHistory::default();
        let mut rows = vec![0u32; ENGRAM_ROWS_PER_TOKEN];
        assert!(l.hash(&mut h, &[-1], None, &mut rows).is_err(), "negative token");
        assert!(l.hash(&mut h, &[9999], None, &mut rows).is_err(), "token past vocab");
        let mut short = vec![0u32; ENGRAM_ROWS_PER_TOKEN - 1];
        assert!(l.hash(&mut h, &[1], None, &mut short).is_err(), "short row buffer");
        assert!(
            l.hash(&mut h, &[1, 2], Some(&[1]), &mut rows).is_err(),
            "mask length must match"
        );
    }

    /// Against the real model file, when one is pointed at by DS4_V41_GGUF.
    ///
    /// Reads the layout out of the metadata and validates it, which exercises
    /// the layer-major split of `primes`/`multipliers` against the file that
    /// motivated it -- the prime-sum invariant is the check that the split is
    /// the right way round.
    #[test]
    fn real_v41_layout_validates() {
        let Ok(path) = std::env::var("DS4_V41_GGUF") else {
            eprintln!("DS4_V41_GGUF unset; skipping the real-file engram layout check");
            return;
        };
        let g = crate::gguf::GgufFile::open(std::path::Path::new(&path)).expect("open");
        let l = EngramLayout::from_gguf(&g).expect("engram layout");
        assert_eq!(l.token_map.len(), 129_280, "V4.1 vocab");
        assert_eq!(l.compressed_vocab_size, 99_092);
        assert_eq!(l.pad_id, 2);
        for layer in 0..ENGRAM_LAYERS {
            let sum: u64 = l.primes[layer].iter().map(|&p| p as u64).sum();
            assert_eq!(sum, l.rows[layer] as u64, "layer {layer} primes tile the table");
            eprintln!("layer {layer}: {} rows from 24 primes", l.rows[layer]);
        }
        // And the row count matches the engram tensor's own second dimension.
        for (i, t) in g.tensors.iter().filter(|t| t.name.contains("engram_embd")).enumerate() {
            assert_eq!(t.dims[0], ENGRAM_ROW_BYTES as u64, "{}", t.name);
            assert_eq!(t.dims[1], l.rows[i] as u64, "{} rows vs metadata", t.name);
        }
    }


    /// Build a table file with `rows` distinguishable rows after `pad` bytes of
    /// leading junk, so the reader's offset arithmetic has something to get
    /// wrong. Row `i` holds code `i % 120` in every slot and scale 127 (2^0).
    fn write_toy_table(pad: usize, rows: u32) -> (tempfile_shim::TempPath, Vec<Vec<f32>>) {
        use std::io::Write;
        let path = tempfile_shim::TempPath::new("engram_toy");
        let mut f = std::fs::File::create(&path.0).unwrap();
        f.write_all(&vec![0xABu8; pad]).unwrap();
        let mut expect = Vec::new();
        for i in 0..rows {
            let mut raw = [0u8; ENGRAM_ROW_BYTES];
            raw[..ENGRAM_DIM].fill((i % 120) as u8);
            raw[ENGRAM_DIM..].fill(127);
            f.write_all(&raw).unwrap();
            let mut want = vec![0.0f32; ENGRAM_DIM];
            decode_engram_row(&raw, &mut want).unwrap();
            expect.push(want);
        }
        f.flush().unwrap();
        (path, expect)
    }

    /// Streaming one token at a time is the same rows as hashing the run.
    ///
    /// `EngramReader` exists because a decode step has one token and the hash
    /// needs the history behind it, so the reader advances that history per
    /// call. Everything downstream rests on that being identical to the batch
    /// hash the harness used to do up front -- and "it is the same loop" is an
    /// argument about the code, not a measurement of it. This is the
    /// measurement, over toy tables so it runs on any machine rather than only
    /// where the 110 GB export is mounted.
    #[test]
    fn streaming_one_token_at_a_time_is_the_batch_rows() {
        let layout = toy_layout();
        let (p0, _) = write_toy_table(0, layout.rows[0]);
        let (p1, _) = write_toy_table(512, layout.rows[1]);
        let open = || {
            vec![
                EngramTable::open(&p0.0, 0, layout.rows[0]).unwrap(),
                EngramTable::open(&p1.0, 512, layout.rows[1]).unwrap(),
            ]
        };

        // Repeats and a 0 so the sticky-pad path and the token map's wrap are
        // both crossed, and long enough that the history is full partway in.
        let tokens: Vec<i32> = vec![5, 5, 0, 61, 12, 1, 38, 20, 5, 31, 0, 7];

        // The batch way: one hash over the whole run, then read each position.
        let tables = open();
        let mut history = EngramHistory::default();
        let mut ids = vec![0u32; tokens.len() * ENGRAM_ROWS_PER_TOKEN];
        layout.hash(&mut history, &tokens, None, &mut ids).unwrap();
        let batch: Vec<Vec<Vec<f32>>> = (0..tokens.len())
            .map(|p| {
                (0..ENGRAM_LAYERS)
                    .map(|l| {
                        let mut out = vec![0.0f32; ENGRAM_COLS * ENGRAM_DIM];
                        let from = p * ENGRAM_ROWS_PER_TOKEN + l * ENGRAM_COLS;
                        tables[l].read_rows(&ids[from..from + ENGRAM_COLS], &mut out).unwrap();
                        out
                    })
                    .collect()
            })
            .collect();

        // The streaming way: a token at a time, history carried inside.
        let mut reader = EngramReader::from_tables(layout.clone(), open()).unwrap();
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
        for (p, &tok) in tokens.iter().enumerate() {
            let got = reader.rows_for(tok).unwrap();
            assert_eq!(got.len(), ENGRAM_LAYERS);
            for l in 0..ENGRAM_LAYERS {
                assert_eq!(
                    bits(&got[l]),
                    bits(&batch[p][l]),
                    "position {p} layer {l}: streaming row differs from the batch row"
                );
            }
        }
        assert_eq!(reader.positions(), tokens.len() as u64);

        // The history really is carried: the same token at a different position
        // must give different rows, or this test would pass against a reader
        // that ignored the history entirely. Positions 0 and 1 are both token 5
        // and position 1 is the one with a real token behind it.
        assert_ne!(
            bits(&batch[0][0]),
            bits(&batch[1][0]),
            "token 5 hashed the same at positions 0 and 1, so the history is not in the hash \
             and this gate proves nothing"
        );

        // And a reset starts the sequence over, which is what a new prompt needs.
        reader.reset();
        assert_eq!(reader.positions(), 0);
        let again = reader.rows_for(tokens[0]).unwrap();
        assert_eq!(bits(&again[0]), bits(&batch[0][0]), "reset did not restore the first position");
    }

    /// A table paired with the wrong layer's layout is refused at construction.
    ///
    /// This is the failure that cannot be caught later: a hashed index is taken
    /// modulo this layer's primes, so against the other layer's extent every
    /// read is in bounds and every row is simply the wrong row.
    #[test]
    fn a_reader_refuses_tables_paired_with_the_wrong_layer() {
        let layout = toy_layout();
        let (p0, _) = write_toy_table(0, layout.rows[0]);
        let (p1, _) = write_toy_table(0, layout.rows[1]);
        assert_ne!(layout.rows[0], layout.rows[1], "the toy layers must differ for this to test");

        // Swapped.
        let swapped = vec![
            EngramTable::open(&p1.0, 0, layout.rows[1]).unwrap(),
            EngramTable::open(&p0.0, 0, layout.rows[0]).unwrap(),
        ];
        assert!(
            EngramReader::from_tables(layout.clone(), swapped).is_err(),
            "a reader accepted the two layers' tables the wrong way round"
        );

        // And too few.
        let short = vec![EngramTable::open(&p0.0, 0, layout.rows[0]).unwrap()];
        assert!(EngramReader::from_tables(layout, short).is_err(), "a reader accepted one table");
    }

    /// The replay adapter refuses to drift out of step with the walk.
    #[test]
    fn precomputed_rows_check_the_token_they_were_built_for() {
        let width = ENGRAM_COLS * ENGRAM_DIM;
        let tokens = vec![4i32, 9, 4];
        let rows: Vec<Vec<Vec<f32>>> = (0..3)
            .map(|p| (0..ENGRAM_LAYERS).map(|l| vec![(p * 10 + l) as f32; width]).collect())
            .collect();
        let mut r = PrecomputedRows::new(tokens.clone(), rows).unwrap();
        assert_eq!(r.rows_for(4).unwrap()[0][0], 0.0);
        // Position 1 is token 9; handing it 4 again is a walk that has drifted.
        assert!(r.rows_for(4).is_err(), "the replay accepted the wrong token for position 1");

        // Past the end is an error and not a wrap back to position 0.
        let mut z = PrecomputedRows::zeros(vec![7i32]).unwrap();
        assert!(z.rows_for(7).unwrap().iter().all(|l| l.iter().all(|v| *v == 0.0)));
        assert!(z.rows_for(7).is_err(), "the replay ran off the end of its rows");

        // A mis-shaped dump is refused up front rather than at the position
        // that happens to be short.
        assert!(PrecomputedRows::new(vec![1], vec![vec![vec![0.0; width]]]).is_err(), "one layer");
        assert!(
            PrecomputedRows::new(vec![1, 2], vec![vec![vec![0.0; width]; ENGRAM_LAYERS]]).is_err(),
            "two tokens against one position"
        );
    }

    /// Reader width changes the queue depth and nothing else.
    ///
    /// Row order in `out` must be the REQUEST's order at every width, so the
    /// widths are bit-comparable -- and the comparison is against width 1,
    /// which is the serial reader this replaced.
    ///
    /// The run counter is the part that makes this gate worth having. Bit
    /// identity is exactly what a width that silently collapsed to one reader
    /// would also produce, so the output alone cannot tell "16 readers agree
    /// with 1" from "there was only ever 1". Counting the runs the reader
    /// actually executed distinguishes them, and the request deliberately
    /// includes a repeated row and a short final run.
    #[test]
    fn every_reader_width_reads_the_same_bytes_in_the_same_order() {
        let (path, expect) = write_toy_table(4096, 40);
        let t = EngramTable::open(&path.0, 4096, 40).unwrap();

        // 13 rows: with width 4 that is runs of 4,4,4,1 -- the last short, and
        // 13 is not a multiple of any width tested, so an off-by-one in the
        // ceil-division would drop or duplicate a row.
        let req = [7u32, 7, 0, 39, 12, 1, 38, 20, 3, 31, 19, 5, 7];
        let mut base = vec![0.0f32; req.len() * ENGRAM_DIM];
        let runs0 = t.reader_runs();
        t.read_rows_wide(&req, &mut base, 1).unwrap();
        assert_eq!(
            t.reader_runs() - runs0,
            1,
            "width 1 must be exactly one run -- that is what serial means"
        );
        for (i, &r) in req.iter().enumerate() {
            assert_eq!(
                &base[i * ENGRAM_DIM..(i + 1) * ENGRAM_DIM],
                &expect[r as usize][..],
                "width 1 row {i}"
            );
        }

        for width in [2usize, 3, 4, 8, 13, 16, 64] {
            let mut got = vec![0.0f32; req.len() * ENGRAM_DIM];
            let before = t.reader_runs();
            t.read_rows_wide(&req, &mut got, width).unwrap();
            let runs = t.reader_runs() - before;
            // Clamped to the rows asked for, so 16 and 64 both become 13.
            let expect_runs = req.len().div_ceil(req.len().div_ceil(width.min(req.len())));
            assert_eq!(runs, expect_runs as u64, "width {width} executed {runs} runs");
            assert!(runs > 1, "width {width} collapsed to a single reader");
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
            assert_eq!(bits(&got), bits(&base), "width {width} is not width 1");
        }

        // A bad index is refused before any reader starts, at every width.
        for width in [1usize, 4, 16] {
            let bad = [0u32, 40];
            let mut out = vec![0.0f32; bad.len() * ENGRAM_DIM];
            assert!(
                t.read_rows_wide(&bad, &mut out, width).is_err(),
                "width {width} accepted a row past the end"
            );
            assert!(
                out.iter().all(|v| *v == 0.0),
                "width {width} wrote part of a refused request"
            );
        }
    }

    /// Rows come back from the offset they were written to, in order, decoded.
    #[test]
    fn table_reads_the_row_it_was_asked_for() {
        let (path, expect) = write_toy_table(4096, 40);
        let t = EngramTable::open(&path.0, 4096, 40).unwrap();
        assert_eq!(t.rows(), 40);

        // Individually, out of order -- a reader that ignored the index would
        // pass an in-order check.
        let mut got = vec![0.0f32; ENGRAM_DIM];
        for &r in &[39u32, 0, 17, 1, 38] {
            t.read_row(r, &mut got).unwrap();
            assert_eq!(got, expect[r as usize], "row {r}");
        }

        // And as a batch, which must preserve request order including repeats.
        let req = [7u32, 7, 0, 39, 12];
        let mut out = vec![0.0f32; req.len() * ENGRAM_DIM];
        t.read_rows(&req, &mut out).unwrap();
        for (i, &r) in req.iter().enumerate() {
            assert_eq!(
                &out[i * ENGRAM_DIM..(i + 1) * ENGRAM_DIM],
                &expect[r as usize][..],
                "batch slot {i} (row {r})"
            );
        }
    }

    /// The extent check is what makes a validated row index safe, so a file
    /// too short for the claimed rows must be refused at open.
    #[test]
    fn table_open_refuses_a_short_file() {
        let (path, _) = write_toy_table(0, 8);
        assert!(EngramTable::open(&path.0, 0, 8).is_ok());
        assert!(
            EngramTable::open(&path.0, 0, 9).is_err(),
            "9 rows do not fit in an 8-row file"
        );
        assert!(
            EngramTable::open(&path.0, ENGRAM_ROW_BYTES as u64, 8).is_err(),
            "8 rows do not fit after skipping one"
        );
        assert!(EngramTable::open(&path.0, 0, 0).is_err(), "a table needs rows");
    }

    /// An out-of-range request is refused, and a bad batch writes nothing.
    #[test]
    fn table_refuses_rows_past_the_end() {
        let (path, _) = write_toy_table(0, 8);
        let t = EngramTable::open(&path.0, 0, 8).unwrap();
        let mut one = vec![0.0f32; ENGRAM_DIM];
        assert!(t.read_row(8, &mut one).is_err(), "row 8 of an 8-row table");

        let mut out = vec![9.0f32; 2 * ENGRAM_DIM];
        assert!(t.read_rows(&[0, 8], &mut out).is_err());
        assert!(
            out.iter().all(|&v| v == 9.0),
            "a rejected batch must not have written a partial result"
        );
    }

    /// Against the real table, when DS4_V41_GGUF points at a model.
    ///
    /// Opens the engram tensor at its real offset and reads rows the hash
    /// actually produces, which ties the three pieces together: layout -> row
    /// indices -> decoded values.
    #[test]
    fn real_v41_table_reads_hashed_rows() {
        let Ok(path) = std::env::var("DS4_V41_GGUF") else {
            eprintln!("DS4_V41_GGUF unset; skipping the real-file engram table check");
            return;
        };
        let p = std::path::Path::new(&path);
        let g = crate::gguf::GgufFile::open(p).expect("open");
        let layout = EngramLayout::from_gguf(&g).expect("layout");

        let t0 = g
            .tensors
            .iter()
            .find(|t| t.name == "blk.1.engram_embd.weight")
            .expect("layer-0 engram tensor");
        let table = EngramTable::open(p, g.tensor_data_offset + t0.offset, layout.rows[0])
            .expect("open table");
        assert_eq!(table.rows(), layout.rows[0]);

        // Hash a short prompt and read layer 0's 24 rows for its last token.
        let tokens: Vec<i32> = vec![100, 200, 300, 400, 500];
        let mut rows = vec![0u32; tokens.len() * ENGRAM_ROWS_PER_TOKEN];
        let mut h = EngramHistory::default();
        layout.hash(&mut h, &tokens, None, &mut rows).expect("hash");
        let last = &rows[(tokens.len() - 1) * ENGRAM_ROWS_PER_TOKEN..];
        let layer0 = &last[..ENGRAM_COLS];

        let mut out = vec![0.0f32; ENGRAM_COLS * ENGRAM_DIM];
        table.read_rows(layer0, &mut out).expect("read hashed rows");
        let finite = out.iter().filter(|v| v.is_finite()).count();
        assert_eq!(finite, out.len(), "every decoded engram value must be finite");
        let peak = out.iter().fold(0f32, |m, v| m.max(v.abs()));
        assert!(peak > 0.0 && peak < 1e4, "decoded engram peak {peak} is implausible");
        eprintln!(
            "layer 0: read {} hashed rows, peak |v| {peak:.4}, rows {:?}..",
            ENGRAM_COLS,
            &layer0[..4]
        );
    }

    /// Minimal temp-path helper: this crate has no dev-dependency on tempfile
    /// and one test file does not justify adding one.
    mod tempfile_shim {
        pub struct TempPath(pub std::path::PathBuf);
        impl TempPath {
            pub fn new(tag: &str) -> Self {
                let mut p = std::env::temp_dir();
                let n = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos();
                p.push(format!("{tag}_{}_{n}.bin", std::process::id()));
                Self(p)
            }
        }
        impl Drop for TempPath {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.0);
            }
        }
    }

    /// The row is 264 bytes for the reason the constants say it is.
    #[test]
    fn row_layout_is_values_then_scales() {
        assert_eq!(ENGRAM_DIM + ENGRAM_DIM / ENGRAM_SCALE_GROUP, ENGRAM_ROW_BYTES);
        assert_eq!(ENGRAM_DIM / ENGRAM_SCALE_GROUP, 8);
        let mut out = [0.0f32; ENGRAM_DIM];
        assert!(decode_engram_row(&[0u8; 263], &mut out).is_err());
        assert!(decode_engram_row(&[0u8; 265], &mut out).is_err());
    }
}
