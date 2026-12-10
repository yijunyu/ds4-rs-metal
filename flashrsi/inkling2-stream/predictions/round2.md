# Round 2 — M1: the loader opens the set; the KPI stays zero

Written 2026-12-10, before the round's served measurement. The engine **did** change this round
(`crates/ds4_metal/src/inkling2.rs`, the `inkling2` arm in `crates/ds4_server/src/backend.rs`, and the
`inkling2_probe` binary), but no decode graph was added.

## What was read before predicting

- `crates/ds4_engine/src/glm5_stream.rs:204` already provides `ShardedGguf`: it opens a split set,
  indexes every tensor by name, and exposes shard 0's metadata. It resolves siblings from the
  `-of-N.gguf` filename, which is **not** enough on its own: the loader must also refuse a set whose
  declared `split.count` does not match the files present, and a renamed set must still open. The
  new `resolve_split_set` does both and hands ordered paths to `ShardedGguf::open_paths`.
- Shard 0 carries all 73 metadata KVs and **zero** tensors; shards 1-4 carry 4 KVs each and all 1,092
  tensors. The split keys are typed `u16` (`split.no`, `split.count`), which the first build's
  unsigned reader did not accept — a real defect in the loader, found by running it.
- `inkling2.attention.sliding_window_pattern` is 48 booleans: 40 sliding-window layers and 8 global
  ones (every sixth, from layer 5). Global layers carry `attn_q/k/v_inp_norm`, `attn_k/v_conv_proj`,
  and **no** `attn_norm`; sliding layers carry `attn_norm` and none of those five.
- `blk.N.attn_res_query.weight` is `[4608]` on sliding layers and `[4608, 3]` on global layers.
  No `inkling2.*` key declares that 3, so the loader pins the observed value and says so in the
  constant's doc comment. What the three streams are is M2's question, not a shape guess this round.
- `tokenizer.ggml.tokens` has 200,058 ids against a 201,024-wide LM head; the 966 gap is reserved.
  `Vocab::from_gguf` already reads the `gpt2` token/merge arrays from shard 0.

## The prediction

| field | value |
|---|---|
| metric | single-stream served decode tok/s, Inkling-2-Small on the ds4 engine |
| direction | flat |
| value | **0.000**, unchanged |
| basis | the arm opens the loader and then refuses; there is no graph to emit a token |

The round's **witnesses**, stated as predictions too:

- **W1** `inkling2_probe` prints `48 layers`, `384 experts (8 used/token)`, `vocab 200058 / 201024`,
  `5 shards (190584243104 B)`, `1092 tensors`, and `ok`;
- **W2** a directory holding one shard is refused with
  `split set declares 5 shards but 1 file(s) are present`;
- **W3** the server's `model load failed:` line now carries the loader summary instead of
  `mmap(...): Invalid argument (os error 22)`;
- **W4** the KPI reader still returns `0.000` with exit 0.

The probe and the partial-set refusal were run **before this prediction was written** (they construct
the instrument; they are not the KPI). The prediction is about the served measurement, which has not
been taken.

## Falsifiers

- **F1** the reader reports a rate above 0 → a graph exists that this round did not add;
- **F2** the reader reports MISSING → the shard-byte guard or path is wrong;
- **F3** the reader exits 3 → the server failed in a way that is not a load refusal (bind, panic,
  transport), so the reader's classification is wrong;
- **F4** the server log carries no loader summary → the `inkling2` arm did not run;
- **F5** the probe's tensor count/bytes do not match the numbers above → the tensor contract, not
  the engine, is the thing that moved.

## What this round is not

It is not a decode path and it does not close the gap. It replaces a refusal that named the wrong
cause (mmapping a directory) with a refusal that names the right one (the loader opened the model and
the graph does not exist yet), and it fixes the model's shape and tensor contract so M2 can start from
a verified set rather than from a guess.
