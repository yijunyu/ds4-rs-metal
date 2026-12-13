# Round 27 - lift the port's 1024-token guard to the protocol and take the first served measurement

Written 2026-12-13, before the edit. Rounds 19-26 built the served path and cut
the prefill from 3.86 s/token (round 21) to 1.657 s/token (round 26); the
protocol arithmetic now fits: 1,880.3 s prefill + 870.1 s decode = 2,750.4 s
against the 3,600 s request budget. The last refusal is not arithmetic and not
the model: it is the port's own guard, `prompt_tokens + max_tokens <= 1024`.

The frozen protocol is a 1,019-token prose fixture wrapped in the chat frame
(`<|message_user|><|content_text|>` + content + `<|end_message|>`, three extra
tokens) plus 128 generated tokens: **1,150 positions**. The model's context is
32,768 and the sliding window (1,024) is applied by the per-layer `kmin` cut,
independently of the session capacity. The decode-attention kernel's threadgroup
table is 2,048 wide and its oldest already-verified regime is `age >= extent`:
the 1,030-row boundary witness (round 18) covers ages 1,024-1,029, where both
the kernel and the CPU oracle take `b = 0`. The 1,024 guard is the port's
witness window, not a model limit.

## The round

1. Add `Inkling2DecodeRunner::max_pos = min(context_length, 2048)` (the kernel's
   table bound) and move the three guards (`prefill`, `step`, the server's
   `need > window`) onto it. The sliding-window cut stays `sliding_window =
   1024`; the 2,048-row attention bound is unchanged and still asserted.
2. Extend the probe's window-boundary witness from 1,030 to **1,150 rows** -
   the protocol's exact maximum visible count - global (1,150 rows, ages to
   1,149) and sliding (1,024 rows, `kmin = 126`), against `cpu_attn_decode`.
3. Run the frozen reader (`kpi_decode_tps.py`, 3 runs) on the full protocol.

## Predictions, with the witness that decides each

P1. **The guard lift admits the protocol.** The server's profile line reports
`prompt=1022tok gen=128tok` (1,019 content tokens + the 3 frame tokens; accept
1,021-1,024) and no "beyond this engine's ... window" error. Witness: the
profile line and the completion body.

P2. **The KPI becomes nonzero for the first time.** At ~1,150 visible positions
the decode step is **6.5-8.5 s/token** (round 26 measured 6.798 s at 350
positions; the attention term grows by about 0.5-0.7 s), so the median
`step(engine)` gives **0.118-0.154 tok/s**. Witness: the reader's three steps
and its last-line number, exit 0.

P3. **All four requests finish inside the 3,600 s HTTP budget.** Prefill
1,022 x 1.657 = 1,693 s + 128 x ~7 s = 896 s = 2,589 s per request; the
reader's wall is ~2.9 h. Witness: four `ds4-profile:` lines, each request's
own completion.

P4. **The 8-token frame is untouched.** The same 4 greedy tokens
(`<|message_model|><|content_thinking|>The user`) and a step inside its measured
band. The change is a bound, not arithmetic.

P5. **The 1,150-row kernel witness holds** rel <= 5e-5, cosine >= 0.999999
against the CPU oracle, global and sliding.

## Falsifiers

- F1: the reader exits 3 (bind, transport, timeout) or prints `0.000` - the
  guard lift did not take effect, or the request still does not fit.
- F2: `step(engine)` outside [6.5, 8.5] s by more than 15% - the
  position-dependent cost differs from the measured one; the decode model is
  wrong, not merely slow.
- F3: the 1,150-row witness fails - ages beyond the 1,024 extent are not
  handled as the CPU oracle handles them, and the window must not be lifted.
- F4: the 8-token frame changes - the edit touched the graph.

## What this round does not claim

Not the target: 6.49 tok/s is 42-55x the predicted rate, and the gap is the
per-token expert stream plus the GPU's own compute, not the guard. Not a
prefill speedup (unchanged). Not KV reuse: each of the four protocol requests
prefills its own session; the reader's wall is the price of that, and the next
round's lever is reusing the post-prefill state across identical requests.
