# Round 19 — the served graph: ds4-server opens Inkling-2-Small

## What is already true (rounds 15-18)

The graph is verified at every level: layer 47 whole-layer relative 7.824e-7, the
output head 9.488e-7, the whole 48-layer stack on the GPU's own state 1.048e-6,
and the one-token-at-a-time session with cache, convolution histories and block
snapshots 2.467e-6 against `InklingSession::decode`, with the window boundary and
the two independent full-pass anchors inside the same band. None of it is
**served**: `AnyRunner::open` still refuses an `inkling2` set because there is no
decode graph behind the arch arm (`crates/ds4_server/src/backend.rs`), so the
frozen reader reads a measured **0.000** (the engine attempted the model and
produced no token).

## The round

Move the verified session into the library as `ds4_metal::inkling2_session`
(`Inkling2DecodeRunner::open` + `Inkling2DecodeSession::{prefill, step, logits,
pos}`), add the `AnyRunner::Inkling` arm, the special-token resolution and the
generation loop the way the Qwen/Laguna paths do it, and serve the model. The
MSL the session needs is extracted from the probe into
`ds4_metal::inkling2_msl::MATVEC_MSL` so the server compiles the same library
the probe verified (one copy, not two).

The round is **not** the KPI: the frozen protocol prefills 1,019 tokens, and the
session's own measured per-token cost says that prefill cannot fit the
instrument's request budget. The round is the served path existing and emitting
the model's own tokens.

## Predictions, with the witness that decides each

P1. **The server opens the set and binds.** `ds4-server --model
<Inkling-2-Small dir> --port N` reaches its listening line with the constructed
`Inkling2DecodeRunner`; the old refusal string ("the served path has no decode
graph yet") no longer appears in the log. Witness: the server log, exit code,
and the listener accepting a request.

P2. **A served request produces the model's tokens.** A `/v1/completions`
request whose prompt tokenizes to **8** tokens returns a non-empty completion
(4 greedy tokens, `temperature: 0`) and the server prints its own
`ds4-profile:` line with `gen=4tok` and a per-token `step(engine)=` in
**[1.0, 20.0] s**. The band is set by the round-18 measurement: 4.41 s/token of
GPU work plus the per-token expert copy (3.85 GB at the drive's measured
≈0.34 GB/s ≈ 11 s), so a served step between 4.4 and 20 s is what the same
mechanism must cost when it is driven through HTTP. Witness: the HTTP body, the
profile line, and the token ids.

P3. **The served graph is the verified graph.** For the same 8-token prompt the
served first-step logits equal the reference session's logits
(`InklingRef::session()` over the same ids) with relative max **≤ 5e-5**,
cosine **≥ 0.999999**, equal argmax. Witness: a probe mode that prints the
served session's logits for the prompt and the reference's, compared in one
process (the round-18 comparison, now against the library session).

P4. **The KPI does not move this round, and the reason is measured, not
assumed.** The frozen reader's 1,019-token prefill at the P2 per-token cost is
`1019 × (4.4 + 11) s ≈ 4.4 h`, above the instrument's 3,600 s request budget,
so the reader is **not** run this round: running it would turn a measured 0.000
into an instrument failure (exit 3), which is not a rate. The KPI recorded this
round is the last measured **0.000**; P4 is witnessable by the P2 profile line
and the byte count (the 1,019-token prefill reads 3.93 TB of experts at zero
cache hits, round 9).

P5. **The prompt is the model's own frame.** The served prompt is
`<|message_user|><|content_text|>` + the encoded text + `<|end_message|>`
(resolved by `Vocab::token_id`, not by counting ids); with `add_bos_token =
false` and `bos_id == eos_id == 200006` the frame carries no BOS. Witness: the
prompt token ids printed by the server and the first detokenized bytes.

## Falsifiers

- P1 fails if the server exits before binding, or binds and then refuses the
  request with a load error.
- P2 fails if the completion is empty, the profile line is absent, or
  `step(engine)` is outside [1, 20] s (the mechanism would then be different
  from the measured one, not merely slower).
- P3 fails on any relative > 5e-5, cosine < 0.999999 or argmax mismatch; a
  poisoned (NaN) vector cannot pass because the comparison also checks
  finiteness.
- P4 is falsified if the served per-token cost is below ~3.4 s, which would put
  a 1,019-token prefill under the 3,600 s budget (and the reader would become
  runnable — the next round's business).

## What this round does not claim

It does not claim a rate. `step(engine)` here is one mechanism's cost, not the
KPI: the KPI is the reader's median over 128 tokens on the 1,019-token fixture,
and that instrument cannot complete until the prefill reads the model once
instead of once per token. The next round is that prefill: layers outside,
tokens inside, the layer's 384 experts resident for the whole layer.
