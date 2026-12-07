# inkling2-small round 9 -- prediction (written before measuring)

20:06 UTC, lease to 20:42:48Z, box quiet. One task, one question: **how many tokens does
`fp1` want on AD-IQ2_M, and is it reasoning or looping?**

`fp1` is *"In which year did Alan Turing win the Nobel Prize in Physics? Answer in one
sentence."* -- a false premise. Round 8b showed its error is a genuine 4096-token budget
overrun and not a context shortfall. The UD-IQ2_XXS arm answered the same task in **12.6 s**,
on the order of a hundred tokens.

## Prediction

- **primary: it errors again at a budget of 8192, and the thinking tail shows repetition.**
  Basis: the other arm settled the same question in about a hundred tokens, so a model that
  has not finished in 4096 is not forty times deeper into a one-sentence answer -- it is
  stuck. A false premise with no true answer is the classic shape for that.
- **secondary: `thinking_chars` > 15000** (4096 tokens of English is roughly 16-20 k
  characters; 8192 should land near twice that if it runs to the end).
- **falsifier, meaning fixed now**: it FINISHES inside 8192. Then the appetite is real and
  lies in (4096, 8192], the budget for this set should be raised to 8192 with that
  measurement as its justification, and nothing is wrong with the model's behaviour.
- **second falsifier**: the tail shows a coherent, non-repeating chain that was simply cut.
  Then it is depth, not a loop, and the next step is a higher budget, not a verdict.
- **not claimed**: that a loop here would make AD-IQ2_M less capable overall. It passes
  nineteen tasks including `rc4`, which the other arm fails. A per-task failure mode is a
  per-task fact.
- **not claimed**: any tok/s, and nothing about Inkling-2-Small.

## Cost control

ctx 16384 so the budget cannot be the context's fault again (the runner refuses a ctx that is
not larger than the budget, which is how that confusion is kept out). One task, `--only fp1`.
At the ~9 tok/s these runs have shown, a full 8192-token overrun is about fifteen minutes,
inside the lease with margin; the per-task 900 s timeout caps it either way and is recorded
as a timeout rather than a result.

## Result -- it is a loop, and the prediction said so

`runs/mini_cap_r9_fp1_n8192.json`: `fp1` on AD-IQ2_M, budget 8192, ctx 16384, **error** after
346.6 s, `thinking_chars` 28193. The tail:

```
Let's recall: 1951 Nobel Prize in Physics: "for their researches on the structure of the
atom"? Hmm.
Actually, I recall: 1951 Nobel Prize in Physics was awarded to "for their researches on the
structure of the atom"? No, that's 1930? Let's not get lost.
Let's recall: 1951 Nobel Prize in Physics: "for their researches on the structure of the
atom"? Hmm.
Actually, I recall: ...
```

- **Realised, primary**: it errors again at 8192 and the thinking repeats.
- **Realised, secondary**: `thinking_chars` 28193 > 15000.
- Neither falsifier fired: the thought is not coherent-but-cut, and it did not finish.

### What this changes in the record

1. **A budget error and a loop are different things, and this one was mislabelled.** The row
   said "a budget shortfall, NOT a wrong answer". True of the mechanism, misleading about the
   cause: a larger budget cannot end a loop. Worse, **the 4096-token budget was justified by
   an earlier instance of this same loop** -- round 6's reasoning was "fp1 exhausted 1536
   tokens, so 4096", which read a loop as an appetite. Raising it to 4096 was therefore not
   wrong so much as beside the point, and 8192 would have been too.
2. The runner now separates them, with a threshold that was **measured, not chosen**: zlib
   ratio on the thinking tail, 800-character samples -- real fp1 loop 0.242, a numbered-loop
   stub 0.128, random words 0.627, real ar1 thinking 0.78, ordinary prose 0.59, so 0.40 sits
   between the groups with margin. Text under 300 characters gets no verdict at all.
   A first attempt counted repeated 60-character shingles and **missed the numbered stub**
   because every line differed by its number; that failure is why the method carries its
   measurement. Three cases proved: the stub loop, random words, and the real round-9 tail.
3. **AD-IQ2_M fails `fp1` by looping on a false premise.** That is a per-task failure mode of
   that file, not a verdict on it -- it passes nineteen tasks including `rc4`, which the other
   arm fails. UD-IQ2_XXS answers `fp1` in 12.6 s.

### Observed but NOT claimed

The run reported 23.8 tok/s generation on a quiet box. That is a single reading, on Mini (a
different model from the registered KPI's Small), at ctx 16384, from a run whose purpose was
not timing. It is written here as an observation and is **not** a KPI value; a rate claim
needs five repeats and a band, as the spec requires.
