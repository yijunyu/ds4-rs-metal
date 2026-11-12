# B-way decode: what hardcodes one row, file by file

Scope for the `n_tokens = 2` slice. Written before any edit so the first change
has a list rather than a hope. The kernels are the easy half: `mul_mv` and the
K-quant matvecs already take `n_tokens` and index rows by `tgpig.y`, and
`MatvecArgs` carries the count. What is single-row is everything that SHAPES a
buffer or decides a grid on the host.

## The step

`crates/ds4_metal/src/v41_step.rs::decode_step(..., pos, token: i32, ...)`

Entry and exit are per token: `token` is one id, `pos` one position, and the
return is one logits row. The `V41State` is one session's. An `n_tokens = 2`
slice needs `tokens: &[i32; 2]`, two `pos`, and either two states or one state
with a sequence axis.

Per layer, in order:

| stage | call | row assumption |
|---|---|---|
| HC mix + project | `hc_mix_norm_then_project` | `residual_hc: &[f32]` is `n_hc*n_embd`; `xbuf` is one row; gates/split are `mix_hc` |
| attention | `encode_attention_decode_heads` | one `q`, one written KV slot; the 128-row window is per sequence |
| output chain | `attention_output_then_after_attention` | `heads_len` is one position's `n_head*head_dim`; `low`/`block`/`after` are one row each |
| router | `RouterAfter` / `router_select` | logits one `n_expert` row; `selected` is one id list |
| shared expert | inside `encode_routed_moe` | `x` is `&[f32]` of `n_embd` |
| routed MoE | `encode_routed_moe` | host `selected`, host slab copy, device slot map absent |

## What that implies for two rows

1. **Activations get a leading 2.** `xbuf`/`obuf` become `[2, d]`; every
   `counted_buffer_with_data` that uploads a row needs the second row appended
   and the kernel's `n_tokens` set to 2 with `tgpig.y` the row.
2. **The HC path is the first blocker, not the matvec.** `encode_hc_mix_norm`
   takes `x_len` and one `xbuf`; `encode_hc_expand` builds `hc_values*4`. Both
   need a row axis before anything downstream can be two rows.
3. **Attention stays per sequence.** Two sequences mean two
   `encode_attention_decode_heads` dispatches into the same command buffer,
   each with its own window and position. That is what `batched_decode.rs` does
   for DS4-Flash; no kernel change.
4. **The MoE cannot batch until the expert cache moves.** `encode_routed_moe`
   takes host `selected` and copies a slab per selection, so two sequences mean
   two slabs and two dispatches. Batching it is the slot-map project
   (`docs/MOE_HYBRID_PLAN.md`), and it is why the plan prices the dense half
   first.

## Order of work

1. Add a `rows: usize` to the HC mix/norm/expand encoders and a `[rows, d]`
   upload helper; verify with `rows = 1` that nothing changes (text gate).
2. Thread `rows` through the project and output chains; attention remains one
   dispatch per sequence.
3. Router: `n_tokens = rows` for the logits matvec; the selection stays per row
   on the host.
4. MoE: leave per sequence for the first measurement. If the dense half does
   not amortise, stop before the slot map.

## What the census says the prize is

Served census at a 5-token prompt, steady state: **125.2 ms step, GPU 48.6,
encode 27.4, drain 44.0, up 9.6**. The dense stages are `attn_project` (10.7
GPU), `attn_out_chain` (17.1) and `routed_moe` (18.4). If only the first two
amortise at B=2, the best case is ~14 ms of GPU saved per pair of tokens, with
the MoE and the drain unchanged. That is the number to beat; the drain column is
already known not to be recoverable wait-by-wait.
