# Round 21 - the pre-MoE path: residual mix, ffn norm, residual add

Written 2026-12-11, before the kernels run.
Rounds 18-20 put the attention half of a layer on Metal. Between that and the MoE sit three
mechanisms:

- **the residual add**: on a non-block layer `cur += inp_sa` (every `attn_res_block_size`th layer
  pushes `inp_sa` instead, which is host bookkeeping, not a kernel);
- **the residual mix**: `mix_states` RMS-normalises each carried state (eps 1e-6), scores it with a
  learned query (`dot(state, query)/sqrt(d)`), softmaxes over states and writes the weighted sum of
  the normalised states. Non-global layers read one query (`attn_res_query` is `[d]`), global layers
  read three (`[3d]`), and the state stack is at most `n_layer/attn_res_block_size + 1 = 9` states;
- **the ffn norm**: `rms_norm_w(x, ffn_norm)` over the model width (4,608), the same weighted RMS
  the model uses everywhere but not yet on Metal.

The probe builds the real layer-1 mix shape from layer-0 data: state 0 is the layer input
(`inp_sa`, the token embedding after `token_embd_norm`) and state 1 is the **GPU attention-tail
output** of round 20. The 9-state / 3-query case uses the same two real states plus seven scaled
compositions, because the remaining real states need the MoE output that is not wired yet. The
oracle is `InklingRef::mix_states` (now public) for the mix and `rms_norm_w` for the norm.

## The prediction

| field | value |
|---|---|
| metric | single-stream served decode tok/s, Inkling-2-Small on the ds4 engine |
| direction | flat |
| value | **0.000**, unchanged |
| basis | the served arm still refuses at load; this round adds kernels, not a served graph |

Witnesses, stated as predictions too:

- **W1** the 2-state, 1-query mix on 3 tokens matches `mix_states` at max |diff| **<= 1e-5**,
  cosine **>= 0.999999**;
- **W2** the 9-state, 3-query mix matches at max |diff| **<= 1e-5**, cosine **>= 0.999999**;
- **W3** `rms_norm_w_rows` over the model width matches `rms_norm_w` on W1's mixed rows at
  max |diff| **<= 1e-5**;
- **W4** the residual add is **bit-exact** (max |diff| 0.0);
- **W5** each dispatch (mix weights, mix apply, norm, add) is **<= 0.005 s**;
- **W6** no served change: the reader is not re-run, `kpi` is null, the measured KPI stays **0.000**.

## Falsifiers

- **F1** a mix mismatch above 1e-5 -> the state normalisation eps, the query scaling, the softmax
  or the weighted-sum order differs;
- **F2** the 9-state case fails while the 2-state case passes -> the per-query weight table or the
  inv-norm sharing is wrong;
- **F3** a norm mismatch above 1e-5 -> the sum-of-squares reduction or the weight application order;
- **F4** the residual add is not bit-exact -> a layout/aliasing bug, not arithmetic;
- **F5** a dispatch above 0.005 s -> it works but is not yet a lever;
- **F6** the served KPI moves.

## What this round is not

It is not the MoE (router selection, SITU, expert matvecs - the expert kernels exist from rounds
10-15 but are not wired into a layer), not the block-stack bookkeeping, not the session state and
not the served graph. The 9-state mix is constructed from two real states plus scaled copies; only
the 2-state case has two independently produced states.
