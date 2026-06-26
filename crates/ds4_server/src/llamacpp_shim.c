// llamacpp_shim.c — a thin C ABI over llama.cpp's by-value-struct C API, so the Rust
// side never has to replicate `llama_model_params` / `llama_context_params` /
// `llama_batch` (version-fragile). Compiled by build.rs against the pinned llama.h.
//
// The shim owns batch construction and position tracking: the caller passes an absolute
// `n_past`, and only the LAST token of each decode is flagged for logits (decode returns
// them via ds4_llama_logits_last).

#include "llama.h"
#include <stdint.h>

void ds4_llama_backend_init(void) {
    llama_backend_init();
}

struct llama_model *ds4_llama_load(const char *path, int32_t n_gpu_layers) {
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = n_gpu_layers;
    mp.use_mmap = true;
    return llama_model_load_from_file(path, mp);
}

struct llama_context *ds4_llama_new_ctx(struct llama_model *m, uint32_t n_ctx,
                                        uint32_t n_batch, int32_t flash_attn) {
    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx;
    cp.n_batch = n_batch;   // logical batch: >= prompt length so prefill is one decode
    cp.n_ubatch = n_batch;  // physical batch: same, so no internal chunking is needed
    cp.flash_attn_type = flash_attn ? LLAMA_FLASH_ATTN_TYPE_ENABLED
                                    : LLAMA_FLASH_ATTN_TYPE_AUTO;
    return llama_init_from_model(m, cp);
}

int32_t ds4_llama_n_vocab(const struct llama_model *m) {
    return llama_vocab_n_tokens(llama_model_get_vocab(m));
}

// Decode `n` tokens for seq 0 at absolute positions [n_past, n_past+n). Requests logits
// for the last token only. Returns llama_decode's status (0 = ok).
int32_t ds4_llama_decode(struct llama_context *ctx, const int32_t *tokens, int32_t n,
                         int32_t n_past) {
    if (n <= 0) {
        return 0;
    }
    struct llama_batch b = llama_batch_init(n, 0, 1);
    for (int32_t i = 0; i < n; i++) {
        b.token[i] = tokens[i];
        b.pos[i] = n_past + i;
        b.n_seq_id[i] = 1;
        b.seq_id[i][0] = 0;
        b.logits[i] = (i == n - 1) ? 1 : 0;
    }
    b.n_tokens = n;
    int32_t rc = llama_decode(ctx, b);
    llama_batch_free(b);
    return rc;
}

const float *ds4_llama_logits_last(struct llama_context *ctx) {
    return llama_get_logits_ith(ctx, -1);
}

void ds4_llama_free_ctx(struct llama_context *c) {
    if (c) {
        llama_free(c);
    }
}

void ds4_llama_free_model(struct llama_model *m) {
    if (m) {
        llama_model_free(m);
    }
}
