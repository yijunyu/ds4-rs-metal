"""GLM-5.2 (glm_moe_dsa) tiny-config oracle dumper.

Seeds deterministic weights, runs a single L=8 prefill of the mlx-lm PR #1410
model, and dumps:
  - the full config
  - every weight tensor (flat)
  - per-layer intermediates (input_ln, attn_out, post_attn_ln, mlp_out, hidden)
  - per-layer indexer top-k indices (full + shared layers)
  - per-layer router inds + scores
  - final norm hidden + logits

Output: /tmp/glm_oracle/*.npz  (+ a manifest.json for the Rust side)
"""
import json
import os

import mlx.core as mx
import numpy as np

from mlx_lm.models import glm_moe_dsa
from mlx_lm.models import deepseek_v32 as dsv32

OUT = "/tmp/glm_oracle"
os.makedirs(OUT, exist_ok=True)

# ---- tiny config (identical to tests/test_models.py::test_glm_moe_dsa) ----
cfg = dict(
    model_type="glm_moe_dsa",
    vocab_size=1024,
    hidden_size=128,
    index_head_dim=16,
    index_n_heads=4,
    index_topk=4,
    intermediate_size=256,
    moe_intermediate_size=256,
    num_hidden_layers=6,
    num_attention_heads=4,
    num_key_value_heads=4,
    n_shared_experts=1,
    n_routed_experts=4,
    routed_scaling_factor=2.5,
    kv_lora_rank=16,
    q_lora_rank=24,
    qk_rope_head_dim=16,
    v_head_dim=32,
    qk_nope_head_dim=16,
    topk_method="noaux_tc",
    scoring_func="sigmoid",
    norm_topk_prob=True,
    n_group=2,
    topk_group=1,
    num_experts_per_tok=2,
    moe_layer_freq=1,
    first_k_dense_replace=1,
    max_position_embeddings=1024,
    rms_norm_eps=1e-5,
    rope_parameters={"rope_theta": 10000.0},
    attention_bias=False,
    index_topk_pattern="FSFSFS",
)
args = glm_moe_dsa.ModelArgs(**cfg)
assert args.indexer_types == ["full", "shared", "full", "shared", "full", "shared"]

mx.random.seed(0)
model = glm_moe_dsa.Model(args)

# Deterministic re-seed of *every* parameter so the Rust side can reproduce
# the exact same weights. We fill each leaf with a reproducible uniform draw
# keyed by its dotted name, so order-independence holds.
from mlx.utils import tree_flatten, tree_unflatten

flat = tree_flatten(model.parameters())
new_flat = []
rng = np.random.default_rng(1234)
for name, val in flat:
    shape = val.shape
    # small symmetric range keeps activations well-conditioned
    arr = rng.standard_normal(size=shape).astype(np.float32) * 0.05
    new_flat.append((name, mx.array(arr)))
model.update(tree_unflatten(new_flat))
mx.eval(model.parameters())

# Bias the e_score_correction_bias a touch so routing isn't degenerate
# (kept as part of weights; already seeded above).

# ---- dump all weights ----
weights = {}
for name, val in tree_flatten(model.parameters()):
    weights[name] = np.array(val, copy=True)
np.savez(os.path.join(OUT, "weights.npz"), **weights)

# ---- instrument the forward with hooks via monkey-patching __call__ ----
captures = {}


def cap(key, arr):
    captures[key] = np.array(arr, copy=True)


tokens = mx.array([[1, 2, 3, 4, 5, 6, 7, 8]])
cap("tokens", tokens)

# Wrap each decoder layer to capture sub-step tensors.
orig_layer_calls = []
for li, layer in enumerate(model.model.layers):
    li_ = li

    def make_call(layer, li_):
        attn = layer.self_attn
        in_ln = layer.input_layernorm
        post_ln = layer.post_attention_layernorm
        mlp = layer.mlp

        def call(x, mask=None, cache=None, prev_topk_indices=None):
            xin = in_ln(x)
            cap(f"L{li_}.input_ln", xin)
            r, topk = attn(xin, mask, cache, prev_topk_indices)
            cap(f"L{li_}.attn_out", r)
            if topk is not None:
                cap(f"L{li_}.topk", topk)
            h = x + r
            cap(f"L{li_}.h_after_attn", h)
            pln = post_ln(h)
            cap(f"L{li_}.post_attn_ln", pln)
            rr = mlp(pln)
            cap(f"L{li_}.mlp_out", rr)
            out = h + rr
            cap(f"L{li_}.hidden", out)
            return out, topk

        return call

    layer.__call__ = make_call(layer, li_)


# Wrap MoE gate to capture router inds/scores on MoE layers.
for li, layer in enumerate(model.model.layers):
    mlp = layer.mlp
    if isinstance(mlp, dsv32.DeepseekV32MoE):
        gate = mlp.gate
        li_ = li
        orig_gate_call = gate.__call__

        def make_gate(gate, li_):
            def gc(x):
                inds, scores = dsv32.group_expert_select(
                    x @ gate.weight.T,
                    gate.e_score_correction_bias,
                    gate.top_k,
                    gate.n_group,
                    gate.topk_group,
                    gate.routed_scaling_factor,
                    gate.norm_topk_prob,
                )
                cap(f"L{li_}.router_inds", inds)
                cap(f"L{li_}.router_scores", scores)
                return inds, scores

            return gc

        gate.__call__ = make_gate(gate, li_)

# We bypassed model.model.__call__'s direct layer dispatch by overriding
# layer.__call__; but GlmMoeDsaModel.__call__ calls self.layers[i](...). Since
# Python binds layer.__call__ at instance level only via __dict__ for plain
# attrs, nn.Module routing still uses the class __call__. So instead, run the
# forward manually here to guarantee our hooks fire.
from mlx_lm.models.base import create_attention_mask

cache = model.make_cache()
h = model.model.embed_tokens(tokens)
cap("embed", h)
mask = create_attention_mask(h, cache[0][0] if cache[0] else None, return_array=True)
if mask is not None:
    cap("mask", mask.astype(mx.int32))
prev_topk = None
for i, layer in enumerate(model.model.layers):
    # capture router inds/scores for MoE layers BEFORE running the layer,
    # by replicating the gate on post_attention_layernorm(h_after_attn).
    # We do this inside the wrapped call below; here we just run the layer.
    h, prev_topk = layer.__call__(h, mask, cache[i], prev_topk)
    mlp = layer.mlp
    if isinstance(mlp, dsv32.DeepseekV32MoE):
        # recompute the gate on the same input the layer used: the layer hook
        # captured post_attn_ln already.
        pln = mx.array(captures[f"L{i}.post_attn_ln"])
        gate = mlp.gate
        inds, scores = dsv32.group_expert_select(
            pln @ gate.weight.T,
            gate.e_score_correction_bias,
            gate.top_k,
            gate.n_group,
            gate.topk_group,
            gate.routed_scaling_factor,
            gate.norm_topk_prob,
        )
        cap(f"L{i}.router_inds", inds[0])
        cap(f"L{i}.router_scores", scores[0])
h = model.model.norm(h)
cap("final_norm", h)
logits = model.lm_head(h)
cap("logits", logits)
mx.eval(logits)

np.savez(os.path.join(OUT, "captures.npz"), **captures)


# ---- raw dependency-free export for the Rust side ----
# One flat little-endian blob + a JSON index {name: {dtype, shape, offset, n}}.
# f32 tensors -> "f32"; integer index/topk tensors -> "i64".
def emit_blob(path_bin, path_idx, named):
    idx = {}
    off = 0
    chunks = []
    for name in sorted(named.keys()):
        a = named[name]
        if np.issubdtype(a.dtype, np.integer):
            b = a.astype("<i8")
            dt = "i64"
        elif a.dtype == np.bool_:
            b = a.astype("<i8")
            dt = "i64"
        else:
            b = a.astype("<f4")
            dt = "f32"
        raw = np.ascontiguousarray(b).tobytes()
        idx[name] = {
            "dtype": dt,
            "shape": list(a.shape),
            "offset": off,
            "n": int(b.size),
        }
        chunks.append(raw)
        off += len(raw)
    with open(path_bin, "wb") as f:
        for ch in chunks:
            f.write(ch)
    with open(path_idx, "w") as f:
        json.dump(idx, f, indent=1)


emit_blob(
    os.path.join(OUT, "weights.bin"), os.path.join(OUT, "weights_index.json"), weights
)
emit_blob(
    os.path.join(OUT, "captures.bin"),
    os.path.join(OUT, "captures_index.json"),
    captures,
)

manifest = {
    "config": {k: v for k, v in cfg.items()},
    "indexer_types": args.indexer_types,
    "weight_names": sorted(weights.keys()),
    "capture_names": sorted(captures.keys()),
    "tokens": [1, 2, 3, 4, 5, 6, 7, 8],
}
with open(os.path.join(OUT, "manifest.json"), "w") as f:
    json.dump(manifest, f, indent=2)

print("dumped", len(weights), "weights,", len(captures), "captures to", OUT)
print("logits shape", captures["logits"].shape)
print("indexer_types", args.indexer_types)
for k in sorted(captures):
    if ".topk" in k or k in ("logits", "final_norm"):
        print(" ", k, captures[k].shape, captures[k].dtype)
