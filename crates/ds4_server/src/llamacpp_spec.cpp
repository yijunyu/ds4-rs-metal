// llamacpp_spec.cpp — a C++ shim over llama.cpp's COMMON-layer speculative API
// (`common_speculative_*`), exposing a tiny C ABI so the Rust side can drive an
// in-process `draft-mtp` self-speculating generation. Compiled by build.rs as C++
// (feature `llamacpp`), linked against libllama-common(+-base).
//
// draft-mtp needs NO separate draft model: the GGUF carries an embedded MTP head
// (`blk.N.nextn.*`), so the draft context is the SAME model opened with
// ctx_type = LLAMA_CONTEXT_TYPE_MTP. The verify/accept loop mirrors
// examples/speculative-simple.cpp, with the one MTP-specific change the example's
// TODO calls out: the draft context is fed via `common_speculative_process()`
// (which extracts the target's pre-norm embeddings and decodes ctx_dft) instead of
// a raw `llama_decode(ctx_dft, ...)`. See tools/server/server-context.cpp for the
// production reference.

#include "common.h"
#include "sampling.h"
#include "speculative.h"
#include "llama.h"

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// C ABI
// ---------------------------------------------------------------------------

extern "C" {

struct ds4_spec_ctx {
    llama_model  * model;    // borrowed (owned by the Rust LlamaRunner)
    llama_context * ctx_tgt; // owned here
    llama_context * ctx_dft; // owned here (MTP, same model)
    common_speculative * spec;
    int  n_max;
    bool use_ckpt_tgt;
    bool use_ckpt_dft;

    // ── streaming session state (valid between spec_prefill and spec_free) ──
    // The monolithic ds4_llama_spec_generate keeps all of this on its stack; the
    // streaming step API (spec_prefill + repeated spec_step) hoists it here so a
    // single draft→verify→accept round can be driven one call at a time.
    common_sampler * smpl;          // persists across steps (accepts every token)
    llama_batch      batch_tgt;     // verify batch, allocated at prefill
    bool             batch_alloc;   // batch_tgt is live and must be freed
    std::vector<llama_token> prompt_tgt;
    std::vector<llama_token> draft;
    common_prompt_checkpoint ckpt;
    llama_token id_last;
    int  n_past;
    int  n_drafted;
    int  n_accept;
    bool finished;                  // an EOG token was produced
};

// Sampler params mirrored from the Rust request (SampleParams + seed). temp<=0 =>
// greedy/argmax so the spec output is byte-identical to a greedy non-spec decode.
struct Ds4SampleParams {
    float   temp;
    int32_t top_k;
    float   top_p;
    float   min_p;
    uint32_t seed;
};

struct ds4_spec_result {
    int32_t n_predict;       // tokens emitted (incl. bonus tokens)
    int32_t n_drafted;       // draft tokens proposed
    int32_t n_accept;        // draft tokens accepted
    double  decode_seconds;  // wall time of the decode loop
};

static const llama_seq_id SEQ0 = 0;

// Fresh greedy sampler (temp<=0 => argmax) so spec vs no-spec are byte-comparable.
static common_sampler * make_greedy(llama_model * model) {
    common_params_sampling sp;
    sp.temp     = 0.0f;         // greedy
    sp.top_k    = 1;
    sp.n_probs  = 0;
    sp.no_perf  = false;
    sp.samplers = { COMMON_SAMPLER_TYPE_TOP_K, COMMON_SAMPLER_TYPE_TEMPERATURE };
    return common_sampler_init(model, sp);
}

// Build a common_sampler honoring the request's params. temp<=0 => greedy/argmax
// (top_k=1); otherwise a top_k → top_p → min_p → temperature chain with the
// request seed, matching how ds4-server's own CPU sampler is parameterised so a
// caller gets the sampling it asked for on the spec path too.
static common_sampler * make_sampler(llama_model * model, const Ds4SampleParams * p) {
    if (!p || p->temp <= 0.0f) {
        return make_greedy(model);
    }
    common_params_sampling sp;
    sp.temp    = p->temp;
    sp.top_k   = p->top_k > 0 ? p->top_k : 0;               // 0 => disabled (all)
    sp.top_p   = (p->top_p > 0.0f && p->top_p <= 1.0f) ? p->top_p : 1.0f;
    sp.min_p   = p->min_p >= 0.0f ? p->min_p : 0.0f;
    sp.seed    = p->seed;
    sp.n_probs = 0;
    sp.no_perf = false;
    sp.samplers = {
        COMMON_SAMPLER_TYPE_TOP_K,
        COMMON_SAMPLER_TYPE_TOP_P,
        COMMON_SAMPLER_TYPE_MIN_P,
        COMMON_SAMPLER_TYPE_TEMPERATURE,
    };
    return common_sampler_init(model, sp);
}

static llama_context * make_ctx(llama_model * model, uint32_t n_ctx, bool mtp) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx    = n_ctx;
    cp.n_batch  = n_ctx < 2048 ? n_ctx : 2048;
    cp.n_ubatch = cp.n_batch;
    cp.n_seq_max = 1;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
    if (mtp) {
        cp.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
        cp.n_rs_seq = 0;
    }
    return llama_init_from_model(model, cp);
}

// Create the target + MTP draft contexts and the speculator. `spec_type` must be
// "draft-mtp" (the only self-drafting path); returns NULL otherwise or on failure.
ds4_spec_ctx * ds4_llama_spec_init(llama_model * model, const char * spec_type,
                                   int n_max, uint32_t n_ctx) {
    if (!model || !spec_type || std::strcmp(spec_type, "draft-mtp") != 0) {
        return nullptr;
    }
    if (n_max <= 0) n_max = 3;
    if (n_ctx == 0) n_ctx = 4096;

    llama_context * ctx_tgt = make_ctx(model, n_ctx, /*mtp=*/false);
    if (!ctx_tgt) return nullptr;

    llama_context * ctx_dft = make_ctx(model, n_ctx, /*mtp=*/true);
    if (!ctx_dft) { llama_free(ctx_tgt); return nullptr; }

    common_params_speculative sp;
    sp.types        = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
    sp.draft.n_max  = n_max;
    sp.draft.n_min  = 0;
    sp.draft.ctx_tgt = ctx_tgt;
    sp.draft.ctx_dft = ctx_dft;

    common_speculative * spec = common_speculative_init(sp, /*n_seq=*/1);
    if (!spec) { llama_free(ctx_dft); llama_free(ctx_tgt); return nullptr; }

    ds4_spec_ctx * S = new ds4_spec_ctx();
    S->model   = model;
    S->ctx_tgt = ctx_tgt;
    S->ctx_dft = ctx_dft;
    S->spec    = spec;
    S->n_max   = n_max;
    S->use_ckpt_tgt = (common_context_can_seq_rm(ctx_tgt) == COMMON_CONTEXT_SEQ_RM_TYPE_FULL);
    S->use_ckpt_dft = (common_context_can_seq_rm(ctx_dft) == COMMON_CONTEXT_SEQ_RM_TYPE_FULL);
    S->smpl        = nullptr;
    S->batch_alloc = false;
    S->id_last     = 0;
    S->n_past      = 0;
    S->n_drafted   = 0;
    S->n_accept    = 0;
    S->finished    = false;
    return S;
}

void ds4_llama_spec_free(ds4_spec_ctx * S) {
    if (!S) return;
    if (S->smpl)       common_sampler_free(S->smpl);
    if (S->batch_alloc) llama_batch_free(S->batch_tgt);
    if (S->spec)    common_speculative_free(S->spec);
    if (S->ctx_dft) llama_free(S->ctx_dft);
    if (S->ctx_tgt) llama_free(S->ctx_tgt);
    delete S;
}

// Tokenize `text` against the model vocab. Returns token count (may exceed cap; then
// out is truncated). add_bos/parse_special mirror a chat/prompt tokenization.
int32_t ds4_llama_spec_tokenize(llama_model * model, const char * text, int add_bos,
                                int32_t * out, int32_t out_cap) {
    const llama_vocab * vocab = llama_model_get_vocab(model);
    std::vector<llama_token> toks = common_tokenize(vocab, std::string(text),
                                                    add_bos != 0, /*parse_special=*/true);
    int32_t n = (int32_t) toks.size();
    for (int32_t i = 0; i < n && i < out_cap; ++i) out[i] = toks[i];
    return n;
}

// Detokenize `tokens` into `out` (NUL-terminated, truncated to out_cap). Returns the
// full untruncated byte length.
int32_t ds4_llama_spec_detokenize(llama_model * model, const int32_t * tokens, int32_t n,
                                  char * out, int32_t out_cap) {
    const llama_vocab * vocab = llama_model_get_vocab(model);
    std::vector<llama_token> v(tokens, tokens + n);
    std::string s = common_detokenize(vocab, v, /*special=*/false);
    int32_t len = (int32_t) s.size();
    int32_t copy = len < out_cap - 1 ? len : out_cap - 1;
    if (out_cap > 0) { std::memcpy(out, s.data(), copy); out[copy] = '\0'; }
    return len;
}

// Prefill the prompt on the target (embeddings feed the MTP draft) and arm the
// per-request streaming state. `sp` sets the sampler for every subsequent step
// (temp<=0 => greedy). Must be called once before ds4_llama_spec_step. Returns 0
// on success, <0 on failure.
int32_t ds4_llama_spec_prefill(ds4_spec_ctx * S,
                               const int32_t * prompt, int32_t n_prompt,
                               const Ds4SampleParams * sp) {
    if (!S || n_prompt <= 0) return -1;

    llama_context * ctx_tgt = S->ctx_tgt;
    llama_context * ctx_dft = S->ctx_dft;
    common_speculative * spec = S->spec;
    llama_memory_t mem_tgt = llama_get_memory(ctx_tgt);
    llama_memory_t mem_dft = llama_get_memory(ctx_dft);

    llama_memory_clear(mem_tgt, true);
    llama_memory_clear(mem_dft, true);

    // Fresh per-request state (spec_prefill may be reused on the same ctx).
    if (S->smpl) { common_sampler_free(S->smpl); S->smpl = nullptr; }
    S->smpl = make_sampler(S->model, sp);
    if (!S->smpl) return -3;
    S->draft.clear();
    S->ckpt = common_prompt_checkpoint();
    S->n_drafted = 0;
    S->n_accept  = 0;
    S->finished  = false;

    // Prompt eval on the target: logits (=> pre-norm embeddings) enabled on EVERY
    // position, because the MTP head consumes the target's per-position embeddings.
    // The LAST prompt token is held back as `id_last`; it enters as the first slot
    // of the first verify batch.
    std::vector<llama_token> inp(prompt, prompt + n_prompt);
    {
        // CHUNK the prompt eval into n_batch-sized llama_decode calls. Passing the whole
        // prompt in one batch trips GGML_ASSERT(n_tokens_all <= cparams.n_batch) in
        // llama_decode for any prompt longer than n_batch (e.g. the prefill-benchmark
        // prompt on Qwen3.6) → the engine aborts and the request returns HTTP 200 with no
        // tokens. The LAST prompt token is held back (id_last) for the first verify batch.
        const int32_t n_batch = (int32_t) llama_n_batch(ctx_tgt);
        const int32_t n_eval  = n_prompt - 1;   // prefill all but the last token
        for (int32_t start = 0; start < n_eval; ) {
            int32_t end = start + (n_batch > 0 ? n_batch : n_eval);
            if (end > n_eval) end = n_eval;
            llama_batch pb = llama_batch_init(end - start, 0, 1);
            for (int32_t i = start; i < end; ++i) {
                common_batch_add(pb, inp[i], i, { SEQ0 }, /*logits=*/true);
            }
            if (pb.n_tokens > 0) {
                if (llama_decode(ctx_tgt, pb) != 0) { llama_batch_free(pb); return -2; }
                common_speculative_process(spec, pb);   // feed embeddings → draft ctx
            }
            llama_batch_free(pb);
            start = end;
        }
    }

    S->id_last = inp.back();
    S->prompt_tgt.assign(inp.begin(), inp.end() - 1);
    S->prompt_tgt.reserve(llama_n_ctx(ctx_tgt));
    S->n_past = n_prompt - 1;

    common_speculative_begin(spec, SEQ0, S->prompt_tgt);

    if (!S->batch_alloc) {
        S->batch_tgt  = llama_batch_init(llama_n_batch(ctx_tgt), 0, 1);
        S->batch_alloc = true;
    }
    return 0;
}

// One draft→verify→accept round. Writes the tokens produced this round (1..n_max+1)
// to `out_toks` (capacity `max_out`) and returns the count. Returns 0 when nothing
// more can be produced (decode failure or the sampler yields nothing); the caller
// then stops. On an EOG token the round still returns it (so the Rust stop logic
// sees it) and marks the session finished. The internal restore-and-retry (partial
// acceptance on a context that can't partially seq_rm) stays inside one call.
int32_t ds4_llama_spec_step(ds4_spec_ctx * S,
                            int32_t * out_toks, int32_t max_out) {
    if (!S || !S->smpl || max_out <= 0) return 0;

    llama_context * ctx_tgt = S->ctx_tgt;
    llama_context * ctx_dft = S->ctx_dft;
    common_speculative * spec = S->spec;
    llama_memory_t mem_tgt = llama_get_memory(ctx_tgt);
    llama_memory_t mem_dft = llama_get_memory(ctx_dft);
    const llama_vocab * vocab = llama_model_get_vocab(S->model);

    std::vector<llama_token> & draft      = S->draft;
    std::vector<llama_token> & prompt_tgt = S->prompt_tgt;
    common_prompt_checkpoint & ckpt       = S->ckpt;
    size_t n_draft = 0;

    while (true) {
        if (draft.empty()) {
            ckpt.update_pos(prompt_tgt.size(),
                            llama_memory_seq_pos_min(mem_tgt, SEQ0),
                            llama_memory_seq_pos_max(mem_tgt, SEQ0));
            if (S->use_ckpt_dft) {
                ckpt.update_dft(ctx_dft, SEQ0, (llama_state_seq_flags)(LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY | LLAMA_STATE_SEQ_FLAGS_ON_DEVICE));
            }

            common_speculative_get_draft_params(spec, SEQ0) = {
                /* .drafting = */ true,
                /* .n_max    = */ -1,
                /* .n_past   = */ S->n_past,
                /* .id_last  = */ S->id_last,
                /* .prompt   = */ &prompt_tgt,
                /* .result   = */ &draft,
            };
            common_speculative_draft(spec);
            n_draft = draft.size();

            if (!draft.empty() && S->use_ckpt_tgt) {
                ckpt.update_tgt(ctx_tgt, SEQ0, (llama_state_seq_flags)(LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY | LLAMA_STATE_SEQ_FLAGS_ON_DEVICE));
            }
            ckpt.load_dft(ctx_dft, SEQ0, (llama_state_seq_flags)(LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY | LLAMA_STATE_SEQ_FLAGS_ON_DEVICE));
            llama_memory_seq_rm(mem_dft, SEQ0, ckpt.pos_max + 1, -1);
        } else {
            n_draft = draft.size();
        }

        // verify batch: [id_last, draft0, draft1, ...], all with logits
        common_batch_clear(S->batch_tgt);
        common_batch_add(S->batch_tgt, S->id_last, S->n_past++, { SEQ0 }, true);
        for (size_t i = 0; i < draft.size(); ++i) {
            common_batch_add(S->batch_tgt, draft[i], S->n_past + (int) i, { SEQ0 }, true);
        }
        if (llama_decode(ctx_tgt, S->batch_tgt) != 0) { return 0; }

        common_speculative_process(spec, S->batch_tgt);   // embeddings → draft ctx

        common_sampler * smpl_save = S->use_ckpt_tgt ? common_sampler_clone(S->smpl) : nullptr;

        std::vector<llama_token> ids = common_sampler_sample_and_accept_n(S->smpl, ctx_tgt, draft);
        if (ids.empty()) { if (smpl_save) common_sampler_free(smpl_save); return 0; }

        // partial acceptance on a context that can't seq_rm partially -> restore checkpoint
        if (S->use_ckpt_tgt && ids.size() - 1 < draft.size()) {
            draft = std::move(ids);
            ckpt.load_tgt(ctx_tgt, SEQ0, (llama_state_seq_flags)(LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY | LLAMA_STATE_SEQ_FLAGS_ON_DEVICE));
            llama_memory_seq_rm(mem_tgt, SEQ0, ckpt.pos_max + 1, -1);
            ckpt.load_dft(ctx_dft, SEQ0, (llama_state_seq_flags)(LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY | LLAMA_STATE_SEQ_FLAGS_ON_DEVICE));
            llama_memory_seq_rm(mem_dft, SEQ0, ckpt.pos_max + 1, -1);
            prompt_tgt.resize(ckpt.n_tokens);
            if (S->smpl) common_sampler_free(S->smpl);
            S->smpl = smpl_save;
            S->n_past = (int) prompt_tgt.size();
            continue;   // re-verify the truncated draft (no output yet)
        }
        if (smpl_save) common_sampler_free(smpl_save);

        common_speculative_accept(spec, SEQ0, (uint16_t)(ids.size() - 1));

        S->n_past    += (int) ids.size() - 1;
        S->n_drafted += (int) n_draft;
        S->n_accept  += (int) ids.size() - 1;

        int n_out = 0;
        for (size_t i = 0; i < ids.size(); ++i) {
            prompt_tgt.push_back(S->id_last);
            S->id_last = ids[i];
            if (n_out < max_out) out_toks[n_out++] = S->id_last;
            if (llama_vocab_is_eog(vocab, S->id_last)) { S->finished = true; break; }
        }

        draft.clear();
        llama_memory_seq_rm(mem_tgt, SEQ0, S->n_past, -1);
        llama_memory_seq_rm(mem_dft, SEQ0, S->n_past, -1);

        return n_out;
    }
}

// Draft/accept counters for the whole request so far (accept-rate logging).
void ds4_llama_spec_stats(ds4_spec_ctx * S, int32_t * n_drafted, int32_t * n_accept) {
    if (!S) return;
    if (n_drafted) *n_drafted = S->n_drafted;
    if (n_accept)  *n_accept  = S->n_accept;
}

// Run a full greedy draft-mtp generation from `prompt`, driving the streaming
// step API so the selftest exercises exactly the serve path. Emits up to
// n_predict tokens, writes them to `out` (capacity out_cap) and fills `res`.
int32_t ds4_llama_spec_generate(ds4_spec_ctx * S,
                                const int32_t * prompt, int32_t n_prompt,
                                int32_t n_predict,
                                int32_t * out, int32_t out_cap,
                                ds4_spec_result * res) {
    if (!S || n_prompt <= 0) return -1;

    Ds4SampleParams greedy = { /*temp=*/0.0f, /*top_k=*/1, /*top_p=*/1.0f, /*min_p=*/0.0f, /*seed=*/0 };
    int rc = ds4_llama_spec_prefill(S, prompt, n_prompt, &greedy);
    if (rc != 0) return rc;

    const int n_max = S->n_max;
    std::vector<int32_t> step_buf(n_max + 1);
    int n_out = 0, n_predict_done = 0;

    const int64_t t_dec_start = ggml_time_us();
    while (n_predict_done < n_predict && !S->finished) {
        int got = ds4_llama_spec_step(S, step_buf.data(), (int32_t) step_buf.size());
        if (got <= 0) break;
        for (int i = 0; i < got; ++i) {
            llama_token t = step_buf[i];
            const bool eog = llama_vocab_is_eog(llama_model_get_vocab(S->model), t);
            n_predict_done++;
            if (eog) { break; }        // don't emit the eog token (matches old shape)
            if (n_out < out_cap) out[n_out++] = t;
            if (n_predict_done >= n_predict) break;
        }
    }
    const int64_t t_dec_end = ggml_time_us();

    if (res) {
        res->n_predict      = n_out;   // emitted (non-eog) tokens, as before
        res->n_drafted      = S->n_drafted;
        res->n_accept       = S->n_accept;
        res->decode_seconds = (t_dec_end - t_dec_start) / 1e6;
    }
    return 0;
}

// No-speculation greedy baseline over a fresh target context (same config as the spec
// target), for an apples-to-apples decode tok/s comparison. Returns 0 on success.
int32_t ds4_llama_plain_generate(llama_model * model, uint32_t n_ctx,
                                 const int32_t * prompt, int32_t n_prompt,
                                 int32_t n_predict,
                                 int32_t * out, int32_t out_cap,
                                 double * out_secs, int32_t * out_np) {
    if (!model || n_prompt <= 0) return -1;
    if (n_ctx == 0) n_ctx = 4096;

    llama_context * ctx = make_ctx(model, n_ctx, /*mtp=*/false);
    if (!ctx) return -2;
    const llama_vocab * vocab = llama_model_get_vocab(model);
    llama_memory_t mem = llama_get_memory(ctx);
    common_sampler * smpl = make_greedy(model);

    // prefill (logits only needed on the last token)
    std::vector<llama_token> inp(prompt, prompt + n_prompt);
    {
        llama_batch pb = llama_batch_init(n_prompt, 0, 1);
        for (int32_t i = 0; i < n_prompt; ++i) {
            common_batch_add(pb, inp[i], i, { SEQ0 }, /*logits=*/ i == n_prompt - 1);
        }
        int rc = llama_decode(ctx, pb);
        llama_batch_free(pb);
        if (rc != 0) { common_sampler_free(smpl); llama_free(ctx); return -3; }
    }

    int n_past = n_prompt;
    int n_out = 0, n_done = 0;
    llama_batch b1 = llama_batch_init(1, 0, 1);

    const int64_t t0 = ggml_time_us();
    for (; n_done < n_predict; ++n_done) {
        llama_token id = common_sampler_sample(smpl, ctx, -1);
        common_sampler_accept(smpl, id, true);
        if (llama_vocab_is_eog(vocab, id)) break;
        if (n_out < out_cap) out[n_out++] = id;

        common_batch_clear(b1);
        common_batch_add(b1, id, n_past++, { SEQ0 }, true);
        if (llama_decode(ctx, b1) != 0) break;
    }
    const int64_t t1 = ggml_time_us();

    if (out_secs) *out_secs = (t1 - t0) / 1e6;
    if (out_np)   *out_np   = n_done;

    (void) mem;
    llama_batch_free(b1);
    common_sampler_free(smpl);
    llama_free(ctx);
    return 0;
}

} // extern "C"
