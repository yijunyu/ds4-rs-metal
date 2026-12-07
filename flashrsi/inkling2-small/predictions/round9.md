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
