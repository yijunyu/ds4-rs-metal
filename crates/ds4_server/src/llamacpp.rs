//! In-process llama.cpp engine (`--engine llamacpp`), linked STATICALLY into `ds4-server`
//! via build.rs (feature `llamacpp`). No separate `llama-server` process is spawned — the
//! sandboxed MAS LaunchAgent serves llama.cpp models in-process, at full GPU clock.
//!
//! The Rust side talks to a thin C ABI shim (`llamacpp_shim.c`) so it never has to
//! replicate llama.cpp's by-value param/batch structs. [`LlamaRunner`] owns the model;
//! [`LlamaSession`] owns a decode context and mirrors the `prefill/logits/step` surface
//! the other engines expose (see `gen::generate_llama`), so ds4-server's CPU sampling +
//! HTTP streaming drive it unchanged.

use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_void};
use std::path::Path;
use std::sync::Once;

#[allow(non_camel_case_types)]
type ggml_backend_dev_t = *mut c_void;

extern "C" {
    // Direct ggml/llama entry points used only by the self-test.
    fn llama_print_system_info() -> *const c_char;
    fn ggml_backend_dev_count() -> usize;
    fn ggml_backend_dev_get(index: usize) -> ggml_backend_dev_t;
    fn ggml_backend_dev_name(dev: ggml_backend_dev_t) -> *const c_char;

    // The C ABI shim (llamacpp_shim.c).
    fn ds4_llama_backend_init();
    fn ds4_llama_load(path: *const c_char, n_gpu_layers: i32) -> *mut c_void;
    fn ds4_llama_new_ctx(
        model: *mut c_void,
        n_ctx: u32,
        n_batch: u32,
        flash_attn: i32,
    ) -> *mut c_void;
    fn ds4_llama_n_vocab(model: *mut c_void) -> i32;
    fn ds4_llama_decode(ctx: *mut c_void, tokens: *const i32, n: i32, n_past: i32) -> i32;
    fn ds4_llama_logits_last(ctx: *mut c_void) -> *const f32;
    fn ds4_llama_free_ctx(ctx: *mut c_void);
    fn ds4_llama_free_model(model: *mut c_void);

    // The C++ speculative shim (llamacpp_spec.cpp) — draft-mtp self-speculation.
    fn ds4_llama_spec_init(
        model: *mut c_void,
        spec_type: *const c_char,
        n_max: i32,
        n_ctx: u32,
    ) -> *mut c_void;
    fn ds4_llama_spec_free(ctx: *mut c_void);
    fn ds4_llama_spec_tokenize(
        model: *mut c_void,
        text: *const c_char,
        add_bos: i32,
        out: *mut i32,
        out_cap: i32,
    ) -> i32;
    fn ds4_llama_spec_detokenize(
        model: *mut c_void,
        tokens: *const i32,
        n: i32,
        out: *mut c_char,
        out_cap: i32,
    ) -> i32;
    fn ds4_llama_spec_generate(
        ctx: *mut c_void,
        prompt: *const i32,
        n_prompt: i32,
        n_predict: i32,
        out: *mut i32,
        out_cap: i32,
        res: *mut Ds4SpecResult,
    ) -> i32;
    fn ds4_llama_plain_generate(
        model: *mut c_void,
        n_ctx: u32,
        prompt: *const i32,
        n_prompt: i32,
        n_predict: i32,
        out: *mut i32,
        out_cap: i32,
        out_secs: *mut f64,
        out_np: *mut i32,
    ) -> i32;

    // Streaming step API over the spec context (llamacpp_spec.cpp) — drives
    // draft-mtp incrementally so ds4-server's own sampler/stop/SSE pipeline runs.
    fn ds4_llama_spec_prefill(
        ctx: *mut c_void,
        prompt: *const i32,
        n_prompt: i32,
        sp: *const Ds4SampleParams,
    ) -> i32;
    fn ds4_llama_spec_step(ctx: *mut c_void, out_toks: *mut i32, max_out: i32) -> i32;
    fn ds4_llama_spec_stats(ctx: *mut c_void, n_drafted: *mut i32, n_accept: *mut i32);
}

/// Sampler params handed to the spec step API (mirrors the C `Ds4SampleParams`).
/// `temp <= 0` selects greedy/argmax on the C side.
#[repr(C)]
#[derive(Clone, Copy)]
struct Ds4SampleParams {
    temp: f32,
    top_k: i32,
    top_p: f32,
    min_p: f32,
    seed: u32,
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
struct Ds4SpecResult {
    n_predict: i32,
    n_drafted: i32,
    n_accept: i32,
    decode_seconds: f64,
}

static BACKEND_INIT: Once = Once::new();
fn backend_init() {
    BACKEND_INIT.call_once(|| unsafe { ds4_llama_backend_init() });
}

fn cstr(p: *const c_char) -> String {
    if p.is_null() {
        return String::new();
    }
    unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
}

/// Owns the loaded llama.cpp model. Shared across requests (like the other runners); the
/// model is immutable after load, so it is `Send`/`Sync`. Each request gets its own
/// [`LlamaSession`] (its own KV context).
pub struct LlamaRunner {
    model: *mut c_void,
    n_vocab: usize,
    n_ctx: u32,
    /// Speculative-decode type (e.g. "draft-mtp"). `None` → plain decode.
    spec_type: Option<String>,
    /// Separate draft-model path for the general (non-self-drafting) case. `None`
    /// with `draft-mtp` → the embedded MTP head (same model). NOT yet wired for a
    /// separate file (see `SpecSession::new`).
    draft_model: Option<String>,
}

// The model handle is only ever read after load; contexts (mutable state) are per-session.
/// How many layers to offload to the GPU, default "all" (999, matching
/// `llama-server -ngl 999`).
///
/// Exposed because full offload is not always POSSIBLE. llama.cpp allocates a Metal
/// buffer for every offloaded layer, so a model larger than unified memory cannot be
/// loaded at 999 at all — the allocation fails and the load returns null. Kimi K3's
/// IQ1_S quant is 528 GiB, larger than any Mac, and is the first catalogued model in
/// that class.
///
/// Lowering this leaves the un-offloaded layers to be read from the mmap'd GGUF, which
/// the OS pages in on demand. That is NOT our SSD-stream mode — there is no bounded
/// resident expert cache and no prefetch, just the page cache — and decode is bounded by
/// SSD random reads, so expect it to be slow. It is the difference between "cannot load"
/// and "loads and runs slowly".
fn n_gpu_layers() -> i32 {
    std::env::var("DS4_NGL")
        .ok()
        .and_then(|s| s.trim().parse::<i32>().ok())
        .filter(|v| *v >= 0)
        .unwrap_or(999)
}

unsafe impl Send for LlamaRunner {}
unsafe impl Sync for LlamaRunner {}

impl LlamaRunner {
    /// Load `path` onto the GPU — all layers by default, or `DS4_NGL` of them (see
    /// [`n_gpu_layers`], which exists for models too large to be fully resident).
    /// `ctx` caps the KV context and doubles as the logical batch size so a whole prompt
    /// prefills in one `llama_decode`.
    pub fn open(path: &Path, ctx: u32) -> Result<Self, String> {
        Self::open_with_spec(path, ctx, None, None)
    }

    /// Like [`open`](Self::open) but arms speculative decode: `spec_type` (e.g.
    /// `"draft-mtp"`) selects the speculator; `draft_model` is a separate draft
    /// GGUF path for the general case (`None` with `draft-mtp` uses the embedded
    /// head, the only path wired end-to-end today).
    pub fn open_with_spec(
        path: &Path,
        ctx: u32,
        spec_type: Option<String>,
        draft_model: Option<String>,
    ) -> Result<Self, String> {
        backend_init();
        let cpath = CString::new(path.to_string_lossy().as_bytes())
            .map_err(|_| "model path has an interior NUL".to_string())?;
        let model = unsafe { ds4_llama_load(cpath.as_ptr(), n_gpu_layers()) };
        if model.is_null() {
            return Err(format!(
                "llama.cpp failed to load model: {}",
                path.display()
            ));
        }
        let n_vocab = unsafe { ds4_llama_n_vocab(model) };
        if n_vocab <= 0 {
            unsafe { ds4_llama_free_model(model) };
            return Err("llama.cpp reported a non-positive vocab size".to_string());
        }
        Ok(Self {
            model,
            n_vocab: n_vocab as usize,
            n_ctx: ctx.max(1),
            spec_type,
            draft_model,
        })
    }

    pub fn n_vocab(&self) -> usize {
        self.n_vocab
    }

    /// Whether this runner should drive speculative decode (a `spec_type` is set).
    pub fn spec_enabled(&self) -> bool {
        self.spec_type.is_some()
    }
}

impl Drop for LlamaRunner {
    fn drop(&mut self) {
        unsafe { ds4_llama_free_model(self.model) };
    }
}

impl LlamaRunner {
    /// Context length this runner was created with (`-c`). Callers compare a
    /// prompt against it so an oversized one is reported with both numbers
    /// instead of failing inside `llama_decode`.
    pub fn n_ctx(&self) -> u32 {
        self.n_ctx
    }
}

/// A per-request decode context over a [`LlamaRunner`]. Tracks the absolute position so
/// `prefill` then repeated `step` advance the KV cache correctly. `logits()` returns the
/// last decoded token's vocab logits (copied out of llama's internal buffer, which is only
/// valid until the next decode).
pub struct LlamaSession<'a> {
    runner: &'a LlamaRunner,
    ctx: *mut c_void,
    n_batch: u32,
    n_past: i32,
    last: Vec<f32>,
}

/// Physical batch cap for prefill. Bounds the Metal compute/logits buffer (which scales with
/// the batch × vocab) — n_batch = n_ctx blew it up to ~19 GB and failed on a 16 GB Mac.
const PREFILL_BATCH: u32 = 512;

impl<'a> LlamaSession<'a> {
    pub fn new(runner: &'a LlamaRunner) -> Self {
        // n_batch = n_ctx so any prompt up to the context length prefills in one decode
        // (the shim sets n_ubatch to match, so llama does no internal chunking). flash_attn
        // on, matching `-fa on`. n_batch is CAPPED (not = n_ctx): the compute/logits buffer
        // scales with the physical batch, so n_batch = n_ctx (e.g. 32768) demands an ~19 GB
        // Metal buffer — fine on a 128 GB Mac, but it fails allocation on a 16 GB one, which
        // returned HTTP 200 with zero tokens. Cap it and chunk the prefill instead.
        let n_batch = runner.n_ctx.min(PREFILL_BATCH);
        let ctx = unsafe { ds4_llama_new_ctx(runner.model, runner.n_ctx, n_batch, 1) };
        Self {
            runner,
            ctx,
            n_batch,
            n_past: 0,
            last: Vec::new(),
        }
    }

    fn decode(&mut self, toks: &[i32]) -> Result<(), String> {
        if self.ctx.is_null() {
            return Err("llama.cpp context was not created".to_string());
        }
        if toks.is_empty() {
            return Ok(());
        }
        let rc =
            unsafe { ds4_llama_decode(self.ctx, toks.as_ptr(), toks.len() as i32, self.n_past) };
        if rc != 0 {
            return Err(format!(
                "llama_decode failed (rc={rc}) — prompt may exceed the context"
            ));
        }
        self.n_past += toks.len() as i32;
        let p = unsafe { ds4_llama_logits_last(self.ctx) };
        if p.is_null() {
            return Err("llama.cpp returned null logits".to_string());
        }
        self.last = unsafe { std::slice::from_raw_parts(p, self.runner.n_vocab) }.to_vec();
        Ok(())
    }

    /// Prefill the prompt tokens (position 0..), CHUNKED to n_batch so a long prompt never
    /// exceeds the physical batch (which would fail llama_decode) and the compute buffer stays
    /// bounded. Token IDs index the same GGUF vocab ds4-server tokenized with.
    pub fn prefill(&mut self, tokens: &[i32]) -> Result<(), String> {
        self.n_past = 0;
        if tokens.is_empty() {
            return self.decode(tokens);
        }
        let step = (self.n_batch.max(1)) as usize;
        for chunk in tokens.chunks(step) {
            self.decode(chunk)?;
        }
        Ok(())
    }

    /// Append one sampled token and advance.
    pub fn step(&mut self, tok: i32) -> Result<(), String> {
        self.decode(&[tok])
    }

    /// Last decoded token's logits (vocab-length). Empty before the first decode.
    pub fn logits(&self) -> &[f32] {
        &self.last
    }
}

impl Drop for LlamaSession<'_> {
    fn drop(&mut self) {
        unsafe { ds4_llama_free_ctx(self.ctx) };
    }
}

/// A per-request **speculative** decode context (`draft-mtp`) over a
/// [`LlamaRunner`]. Owns a target + MTP-draft llama context and a persistent
/// sampler; `prefill` then repeated `step` drive draft→verify→accept one batch at
/// a time so ds4-server's own stop/detok/SSE pipeline handles each accepted token.
///
/// One `SpecSession` per request (its own KV contexts), mirroring [`LlamaSession`].
pub struct SpecSession<'a> {
    #[allow(dead_code)]
    runner: &'a LlamaRunner,
    ctx: *mut c_void, // ds4_spec_ctx*
    out_buf: Vec<i32>,
}

/// Default draft length (verify batch = n_max+1). `DS4_SPEC_NMAX` overrides.
const SPEC_NMAX_DEFAULT: i32 = 3;

impl<'a> SpecSession<'a> {
    /// Create the speculator for `runner`. Errors (returned, never panicking) so
    /// the caller can fall back to a plain [`LlamaSession`]. A `draft_model` path
    /// is NOT yet supported — only the embedded-head `draft-mtp` path is wired.
    pub fn new(runner: &'a LlamaRunner) -> Result<Self, String> {
        let spec_type = runner
            .spec_type
            .as_deref()
            .ok_or_else(|| "spec not enabled on this runner".to_string())?;
        if let Some(dm) = runner.draft_model.as_deref() {
            return Err(format!(
                "separate draft model `{dm}` is not wired yet — only embedded-head \
                 draft-mtp is supported (omit --spec-draft-model)"
            ));
        }
        let n_max = std::env::var("DS4_SPEC_NMAX")
            .ok()
            .and_then(|v| v.parse::<i32>().ok())
            .filter(|&n| n > 0)
            .unwrap_or(SPEC_NMAX_DEFAULT);
        let ctype =
            CString::new(spec_type).map_err(|_| "spec_type has an interior NUL".to_string())?;
        let ctx = unsafe { ds4_llama_spec_init(runner.model, ctype.as_ptr(), n_max, runner.n_ctx) };
        if ctx.is_null() {
            return Err(format!(
                "spec init failed for `{spec_type}` (model may lack an MTP head, \
                 or spec_type is unsupported)"
            ));
        }
        Ok(Self {
            runner,
            ctx,
            out_buf: vec![0; (n_max + 1) as usize],
        })
    }

    /// Prefill the prompt and arm the sampler from the request params
    /// (`temperature <= 0` → greedy on the C side).
    pub fn prefill(
        &mut self,
        tokens: &[i32],
        temperature: f32,
        top_k: i32,
        top_p: f32,
        min_p: f32,
        seed: u64,
    ) -> Result<(), String> {
        if tokens.is_empty() {
            return Err("empty prompt".to_string());
        }
        let sp = Ds4SampleParams {
            temp: temperature,
            top_k,
            top_p,
            min_p,
            seed: seed as u32,
        };
        let rc =
            unsafe { ds4_llama_spec_prefill(self.ctx, tokens.as_ptr(), tokens.len() as i32, &sp) };
        if rc != 0 {
            return Err(format!("spec prefill failed (rc={rc})"));
        }
        Ok(())
    }

    /// One draft→verify→accept round. Returns the tokens produced this round
    /// (1..=n_max+1), or an empty slice when generation is exhausted (the caller
    /// then stops). The returned tokens are a view into an internal buffer.
    pub fn step(&mut self) -> &[i32] {
        // The internal buffer is sized to a round's max (n_max drafts + 1 token).
        let n = unsafe {
            ds4_llama_spec_step(
                self.ctx,
                self.out_buf.as_mut_ptr(),
                self.out_buf.len() as i32,
            )
        };
        &self.out_buf[..n.clamp(0, self.out_buf.len() as i32) as usize]
    }

    /// (drafted, accepted) counters accumulated over the request.
    pub fn stats(&self) -> (i32, i32) {
        let (mut d, mut a) = (0i32, 0i32);
        unsafe { ds4_llama_spec_stats(self.ctx, &mut d, &mut a) };
        (d, a)
    }
}

impl Drop for SpecSession<'_> {
    fn drop(&mut self) {
        unsafe { ds4_llama_spec_free(self.ctx) };
    }
}

/// Prove the static libs link, the binary runs, and the ggml backends (esp. Metal)
/// registered. Invoked by `ds4-server --llamacpp-selftest`.
pub fn selftest() {
    backend_init();
    let n = unsafe { ggml_backend_dev_count() };
    println!("llama.cpp linked in-process. backend devices: {n}");
    let mut saw_metal = false;
    for i in 0..n {
        let dev = unsafe { ggml_backend_dev_get(i) };
        let name = cstr(unsafe { ggml_backend_dev_name(dev) });
        let lname = name.to_lowercase();
        if lname.contains("metal") || lname.starts_with("mtl") {
            saw_metal = true;
        }
        println!("  device[{i}] = {name}");
    }
    println!(
        "system info: {}",
        cstr(unsafe { llama_print_system_info() })
    );
    println!(
        "{}",
        if saw_metal {
            "OK: Metal backend registered."
        } else {
            "WARN: no Metal device — GPU offload unavailable."
        }
    );
}

/// In-process `draft-mtp` speculative decode vs a no-spec baseline on the SAME model +
/// prompt, greedy. Proves the COMMON-layer (`common_speculative_*`) link + API path
/// works through our static build, and measures the decode speedup. `--spec-selftest`.
pub fn spec_selftest(model_path: &str, n_predict: i32, n_max: i32) {
    backend_init();
    let n_ctx: u32 = 4096;
    let out_cap: i32 = n_predict.max(1) + 8;

    let cpath = match CString::new(model_path) {
        Ok(c) => c,
        Err(_) => {
            eprintln!("model path has an interior NUL");
            return;
        }
    };
    let model = unsafe { ds4_llama_load(cpath.as_ptr(), n_gpu_layers()) };
    if model.is_null() {
        eprintln!("failed to load model: {model_path}");
        return;
    }

    // Fixed prompt (Qwen3 chat format), tokenized against the model vocab.
    let prompt_text = "<|im_start|>user\nExplain how speculative decoding speeds up \
        large language model inference, in a few sentences.<|im_end|>\n<|im_start|>assistant\n";
    let ctext = CString::new(prompt_text).unwrap();
    let mut prompt = vec![0i32; 512];
    let n_prompt = unsafe {
        ds4_llama_spec_tokenize(
            model,
            ctext.as_ptr(),
            1,
            prompt.as_mut_ptr(),
            prompt.len() as i32,
        )
    };
    if n_prompt <= 0 || n_prompt as usize > prompt.len() {
        eprintln!("tokenize failed (n={n_prompt})");
        unsafe { ds4_llama_free_model(model) };
        return;
    }
    prompt.truncate(n_prompt as usize);
    println!("prompt: {n_prompt} tokens, n_predict={n_predict}, draft n_max={n_max}\n");

    let detok = |toks: &[i32]| -> String {
        let mut buf = vec![0i8; 8192];
        unsafe {
            ds4_llama_spec_detokenize(
                model,
                toks.as_ptr(),
                toks.len() as i32,
                buf.as_mut_ptr(),
                buf.len() as i32,
            );
        }
        cstr(buf.as_ptr())
    };

    // --- No-spec baseline ---
    let mut base_out = vec![0i32; out_cap as usize];
    let mut base_secs = 0.0f64;
    let mut base_np = 0i32;
    let rc = unsafe {
        ds4_llama_plain_generate(
            model,
            n_ctx,
            prompt.as_ptr(),
            n_prompt,
            n_predict,
            base_out.as_mut_ptr(),
            out_cap,
            &mut base_secs,
            &mut base_np,
        )
    };
    if rc != 0 {
        eprintln!("plain_generate failed rc={rc}");
        unsafe { ds4_llama_free_model(model) };
        return;
    }
    base_out.truncate(base_np.max(0) as usize);
    let base_tps = if base_secs > 0.0 {
        base_np as f64 / base_secs
    } else {
        0.0
    };
    println!("=== no-spec baseline ===");
    println!("decoded {base_np} tok in {base_secs:.3}s = {base_tps:.2} tok/s");
    println!("text: {}\n", detok(&base_out));

    // --- draft-mtp speculative ---
    let ctype = CString::new("draft-mtp").unwrap();
    let spec = unsafe { ds4_llama_spec_init(model, ctype.as_ptr(), n_max, n_ctx) };
    if spec.is_null() {
        eprintln!(
            "spec_init failed (MTP context could not be created — model may lack an MTP head)"
        );
        unsafe { ds4_llama_free_model(model) };
        return;
    }
    let mut spec_out = vec![0i32; out_cap as usize];
    let mut res = Ds4SpecResult::default();
    let rc = unsafe {
        ds4_llama_spec_generate(
            spec,
            prompt.as_ptr(),
            n_prompt,
            n_predict,
            spec_out.as_mut_ptr(),
            out_cap,
            &mut res,
        )
    };
    if rc != 0 {
        eprintln!("spec_generate failed rc={rc}");
        unsafe { ds4_llama_spec_free(spec) };
        unsafe { ds4_llama_free_model(model) };
        return;
    }
    let spec_np = res.n_predict.max(0);
    spec_out.truncate((spec_np as usize).min(spec_out.len()));
    let spec_tps = if res.decode_seconds > 0.0 {
        res.n_predict as f64 / res.decode_seconds
    } else {
        0.0
    };
    let accept_rate = if res.n_drafted > 0 {
        100.0 * res.n_accept as f64 / res.n_drafted as f64
    } else {
        0.0
    };
    println!("=== draft-mtp speculative ===");
    println!(
        "decoded {spec_np} tok in {:.3}s = {spec_tps:.2} tok/s",
        res.decode_seconds
    );
    println!(
        "draft: {} accepted / {} proposed = {accept_rate:.1}% accept",
        res.n_accept, res.n_drafted
    );
    println!("text: {}\n", detok(&spec_out));

    let speedup = if base_tps > 0.0 {
        spec_tps / base_tps
    } else {
        0.0
    };
    println!("=== summary ===");
    println!("speedup: {speedup:.2}x  ({base_tps:.2} -> {spec_tps:.2} tok/s)");
    let coherent = spec_out == base_out;
    println!("greedy output identical to baseline: {coherent}");

    unsafe { ds4_llama_spec_free(spec) };
    unsafe { ds4_llama_free_model(model) };
}
