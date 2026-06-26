#!/usr/bin/env python3
# Reproduces apps/Ds4LocalLLM SpeedView.benchmarkPrompt (ContentView.swift)
# byte-for-byte, for use as DS4_PROBE_PROMPT with the ds4_metal chunk-prefill
# coherence probes (coherence_onset::chunk_vs_pertoken_freegen, the
# chunk_attn_split bin). This repetitive prompt (16x the same paragraph ->
# extreme token-id skew) is the case where chunk prefill degenerates while
# per-token stays coherent; the needle prompt masks it.
#
#   python3 crates/ds4_metal/tests/gen_bench_prompt.py   # -> bench_prompt.txt (next to this file)
#   DS4_PROBE_PROMPT=.../bench_prompt.txt DS4_FREEGEN_CHECK=1 ... <probe>
#
# Swift multiline `\`-continuation joins lines with NO newline and strips the
# leading indent, so `para` is one long line.
import os

para = (
    "DeepSeek-V4-Flash is a sparse mixture-of-experts transformer that activates only a "
    "small fraction of its parameters per token, pairing multi-head latent attention with "
    "a sliding-window cache, a compressor that summarises distant context, and an indexer "
    "that selects the most relevant key-value slots. On Apple silicon the model runs through "
    "a hand-written Metal kernel bridge: the weights are memory-mapped from a quantized GGUF "
    "file, routed experts stream from the solid-state drive when the footprint exceeds unified "
    "memory, and the lm-head logits are produced by a quantized matrix-vector kernel so the "
    "large floating-point output table never has to stay resident. Prefill processes every "
    "prompt token in parallel before the first output token is sampled, which is why a longer "
    "prompt is required to observe the true prefill throughput of the system under test."
)
s = ("You are given a long technical passage repeated in numbered sections. "
     "Read it carefully, then answer the question at the very end.\n\n")
for i in range(1, 17):
    s += f"Section {i}. " + para + "\n\n"
s += "Question: In three sentences, summarise what makes this model efficient on Apple silicon."

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench_prompt.txt")
with open(out, "w") as f:
    f.write(s)
print(f"wrote {out}: {len(s)} chars")
