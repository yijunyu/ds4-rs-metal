# v41-prefill round 34 -- prediction (written before measuring, 2026-12-06)

Where does a chunk's prefill time sit, measured on the engine that actually
serves this model?

## Why the previous premise was void

v6 said a served prefill is 1019 sequential single-token steps through
`V41DecodeSession::step`, and I called that "read from the source rather than
inferred". It **was** inferred -- what I inferred was **which engine serves this
model**. `backend.rs:127` selects `AnyRunner::Ds41` only when the GGUF's arch is
exactly `"deepseek41"`. The file's header says:

    general.architecture = 'deepseek4'

so it falls through to `AnyRunner::Ds(decode_runner::DecodeRunner)`. Every
instrument of rounds 32 and 33 was on a path this model never takes. **That is
why both printed zero lines** -- the engine was telling me, and I read it first
as a threshold bug and then as a wrong funnel within v41. The campaign's own
name, and the harness's `DS4_V41_BIN` / `DS4_V41_MODEL` / `DS4_V41_CTX`, hid it
for 33 rounds.

Also retracted, from the same reading: I briefly reported an unexploited 4.5x
chunked-prefill lever behind `DS4_PREFILL_CHUNK`, on the strength of an
`(opt-in)` comment. `decode_runner.rs:2000` auto-routes through the chunk driver
for any prompt up to `SINGLE_CHUNK_CAP = 6144`, and ours is 1019. **Chunking is
already on.** `DS4_CHUNK_PHASE_A_BATCH`, the 74->115 tok/s lever, is already
defaulted on too. There is no such lever waiting.

## Design: no code change

`single_buffer_encoder.rs` already carries `DS4_CHUNK_KPROF` -- per-stage wall
time and dispatch counts over eleven stages, dumped by a `Drop` guard on **every**
exit of `prefill_chunk`, Ok or Err. Its own comment records that a tail call
alone was silent because the fault path returned first: the trap that cost me
rounds 23 and 32 was already found and fixed here.

Third time this campaign that the instrument existed and the gap was reading it
on the served path: `arm_uncached` for `F_NOCACHE`, the bridge's `gpu_ns` for GPU
time, now `chunk_kprof`. The lesson is not "look harder" but "look before
writing": every instrument I wrote myself cost a round, every one I found cost
a flag.

## Prediction

LEVEL round: magnitude and delta both LEVELS.

- metric: the largest single stage's share of `[CHUNK_KPROF]` total.
  magnitude **0.50** on **`4_ffn_moe`**, band 0.35-0.80.
- basis: the expert tensors are 148.77 GB of the 156 GB file -- 95.4% of the
  model's bytes -- and per layer the routed expert matmuls carry the FLOPs too.
  Both the bytes and the arithmetic point at the same stage.
- falsifiers, meanings fixed now:
  - **`4_ffn_moe` below 0.35**: the mass is in attention or compression and the
    MoE framing is wrong, which has been this campaign's recurring error shape.
  - **`2c_idxsetup` + `2c_score` + `2c_topk` above 0.30**: the indexer -- V4-Flash's
    sparse-attention selector -- is a first-class cost, and the lever is a
    different one entirely from anything considered in 33 rounds.
  - **`0_phaseA` above 0.20**: `DS4_CHUNK_PHASE_A_BATCH` is not in fact active,
    contradicting the source comment that calls it defaulted on. That would be a
    real, already-built lever -- and would make this the fourth comment in this
    file whose claim did not match the code.
  - **no stage above 0.35**: the cost is spread with no lever, and per the v7 stop
    clause the campaign stops rather than being reframed a fourth time.
- not claimed: that the biggest stage is the right thing to attack. A stage can
  be large and irreducible. This round locates the mass; whether it moves is the
  next question and needs its own prediction.
