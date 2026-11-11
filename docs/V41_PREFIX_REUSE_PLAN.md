# V4.1 cross-request KV prefix reuse: surface and first slice

**Why.** The four-slot KPI is 0.664 tok/s against the reference's 17.5, and
**708 of its 771 s is four prefills** (177-190 s each). The four slots send the
same 1019-token prompt, so after the first session has prefilled it, three more
prefills replay work the engine already did. A prefix cache is the only lever
that can move C4 by a factor rather than a few percent, and it is measurable in
minutes, so it does not depend on the 150-200 ms noise band that now blocks
every single-slot claim.

**What a V4.1 session owns.** `V41DecodeSession`: a `V41State`, an engram
supplier, `pre`, and `pos`.

- `V41State` is entirely host `Vec<Vec<f32>>` -- a 128-row raw-KV ring per
  layer, compressed and index caches per owner, the pair state and the selected
  compressor. At a 1019-token prompt it is tens of MB, so `#[derive(Clone)]`
  is the fork. The device mirrors (`ensure_window`, the index-cache buffer) are
  rebuilt per step from the host rings, keyed by position, so they need no
  copy: a forked session's first step re-arms them.
- `EngramReader` owns a rolling history and a position counter behind
  `Box<dyn EngramRows>`. This is the blocker: the trait has one method and no
  fork. The options are (a) a `fork(&self) -> Box<dyn EngramRows>` on the trait
  with `EngramReader` implementing it (history is small, so a clone is cheap),
  or (b) replay the prompt's tokens through a fresh reader, which is host work
  and cheap in microseconds. (a) is cleaner and keeps the once-per-position
  contract in one place.

**Server slice.** Keep a one-entry cache in the server: the token sequence and
the prefilled `V41State`+engram+pos. On a request whose prompt starts with the
cached sequence (and whose model/session parameters match), build the session,
fork the state, replay nothing, and emit `Prefilled` immediately. Invalidate on
any model or parameter change. The cache is per process, which is what the
four-slot harness needs.

**Measurable gate.** Run `bench/v41_slots.py --json` twice: with the cache off
(`DS4_V41_PREFIX_CACHE=0`) and on. The serving rate must rise from 0.664 toward
the one-prefill floor (~2.0), with all four slots still byte-identical. State
the wall time and the number of prefills performed, not just the rate.

**Risk.** A forked state that is subtly wrong produces fluent text. The gate is
byte-identity across all four slots and against the single-slot fixture; the
`V41State` clone is exact by construction (host rings, no re-rounding).
