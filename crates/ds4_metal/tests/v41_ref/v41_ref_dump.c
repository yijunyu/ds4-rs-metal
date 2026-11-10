/* Reference dump for the Rust DeepSeek V4.1 GPU port: runs antirez's engine one
 * token at a time (ds4_session_eval, i.e. ds41_graph_step, T = 1, never the
 * prefill path) and records every position's logits fingerprint.
 *
 * This is the oracle a new V4.1 host is gated against. Our host will first run
 * on his kernels (V41_BRIDGE_SOURCE), where the bar is bit-identical logits
 * rather than a tolerance, so a difference is unambiguously the host.
 *
 * Build against a ds4 checkout whose objects are already built (make ds4):
 *   sh crates/ds4_metal/tests/v41_ref/build.sh
 * Run FROM that checkout — the engine loads its metal sources from ./metal:
 *   cd ~/work/ds4-main-8db1d1d
 *   ./v41_ref_dump -m MODEL --prompt-file F --n N --out DIR [--ctx C] [--resident]
 *
 * DIR/positions.tsv: pos  token  argmax  argmax_logit  fnv1a64(logit bytes)
 * DIR/tokens.txt:    one token id per line, in order
 *
 * Streaming is ON by default: the Q2 V4.1 file is ~341 GB and does not fit in
 * 128 GiB. --resident turns it off for a machine that can hold the model.
 *
 * The fingerprint is over the raw logit BYTES, so it is a bit-level check. Any
 * tolerance belongs in the comparison, not here.
 */
#include "ds4.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

static char *read_file(const char *path) {
    FILE *fp = fopen(path, "rb");
    if (!fp) { perror(path); exit(1); }
    fseek(fp, 0, SEEK_END);
    long n = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    char *buf = malloc((size_t)n + 1);
    if (!buf || fread(buf, 1, (size_t)n, fp) != (size_t)n) { perror(path); exit(1); }
    buf[n] = 0;
    fclose(fp);
    return buf;
}

static uint64_t fnv1a64(const void *p, size_t n) {
    const unsigned char *b = p;
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    const char *model = NULL, *prompt_file = NULL, *tokens_file = NULL, *out = NULL;
    int want = 16, ctx = 4096, resident = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-m") && i + 1 < argc) model = argv[++i];
        else if (!strcmp(argv[i], "--prompt-file") && i + 1 < argc) prompt_file = argv[++i];
        else if (!strcmp(argv[i], "--tokens-file") && i + 1 < argc) tokens_file = argv[++i];
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) out = argv[++i];
        else if (!strcmp(argv[i], "--n") && i + 1 < argc) want = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ctx") && i + 1 < argc) ctx = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--resident")) resident = 1;
        else { fprintf(stderr, "unknown argument: %s\n", argv[i]); return 2; }
    }
    if (!model || !out || (!prompt_file && !tokens_file)) {
        fprintf(stderr, "usage: see the header comment\n");
        return 2;
    }

    ds4_engine_options opt;
    memset(&opt, 0, sizeof(opt));
    opt.model_path = model;
    opt.backend = DS4_BACKEND_METAL;
    opt.context_size = ctx;
    opt.ssd_streaming = !resident;
    /* V4.1 requires full thinking effort; the CLI refuses anything else. */
    opt.power_percent = 100;

    ds4_engine *e = NULL;
    if (ds4_engine_open(&e, &opt) != 0) { fprintf(stderr, "engine open failed\n"); return 1; }

    ds4_tokens toks = {0};
    if (tokens_file) {
        FILE *fp = fopen(tokens_file, "r");
        if (!fp) { perror(tokens_file); return 1; }
        int t, cap = 0;
        while (fscanf(fp, "%d", &t) == 1) {
            if (toks.len == cap) {
                cap = cap ? cap * 2 : 1024;
                toks.v = realloc(toks.v, (size_t)cap * sizeof(int));
            }
            toks.v[toks.len++] = t;
        }
        fclose(fp);
    } else {
        char *text = read_file(prompt_file);
        ds4_tokenize_text(e, text, &toks);
        free(text);
    }
    if (toks.len < 2) { fprintf(stderr, "need at least two tokens, got %d\n", toks.len); return 1; }
    const int total = want < toks.len ? want : toks.len;
    fprintf(stderr, "tokenized %d, dumping %d positions, ctx %d, streaming %s\n",
            toks.len, total, ctx, resident ? "off" : "on");

    const int vocab = ds4_engine_vocab_size(e);
    float *logits = malloc((size_t)vocab * sizeof(float));
    if (!logits) return 1;

    mkdir(out, 0755);
    char path[1024];
    snprintf(path, sizeof(path), "%s/positions.tsv", out);
    FILE *pos_fp = fopen(path, "w");
    snprintf(path, sizeof(path), "%s/tokens.txt", out);
    FILE *tok_fp = fopen(path, "w");
    if (!pos_fp || !tok_fp) { perror(out); return 1; }

    char err[256];
    ds4_session *s = NULL;
    if (ds4_session_create(&s, e, ctx) != 0 || !s) {
        fprintf(stderr, "session create failed\n");
        return 1;
    }

    const double t0 = now_sec();
    for (int p = 0; p < total; p++) {
        int rc;
        if (p == 0) {
            /* The first token must go through sync: it is the session's only way
             * to open a checkpoint. A one-token sync is the same T = 1 forward. */
            ds4_tokens head = { .v = toks.v, .len = 1, .cap = 1 };
            rc = ds4_session_sync(s, &head, err, sizeof(err));
        } else {
            rc = ds4_session_eval(s, toks.v[p], err, sizeof(err));
        }
        if (rc != 0) { fprintf(stderr, "eval failed at position %d: %s\n", p, err); return 1; }
        if (ds4_session_copy_logits(s, logits, vocab) != vocab) {
            fprintf(stderr, "logit copy failed at position %d\n", p);
            return 1;
        }
        int am = 0;
        for (int i = 1; i < vocab; i++) if (logits[i] > logits[am]) am = i;
        fprintf(pos_fp, "%d\t%d\t%d\t%.9g\t%016llx\n", p, toks.v[p], am, logits[am],
                (unsigned long long)fnv1a64(logits, (size_t)vocab * sizeof(float)));
        fflush(pos_fp);
        fprintf(tok_fp, "%d\n", toks.v[p]);
        fprintf(stderr, "  pos %d token %d -> argmax %d  (%.1f s elapsed)\n",
                p, toks.v[p], am, now_sec() - t0);
    }
    fclose(pos_fp);
    fclose(tok_fp);
    fprintf(stderr, "%d positions in %.1f s\n", total, now_sec() - t0);
    return 0;
}
