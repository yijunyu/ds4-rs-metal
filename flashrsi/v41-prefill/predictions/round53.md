# v41-prefill round 53 -- prediction (written before measuring)

**Did the engine regress since round 34, or do the two reading families differ by arm?**

Round 52 found the seven readings defining the floor of 261.0 (254.7-266.0, mean 260.9)
are **not reproduced** by this session's ten (224.6-264.9, mean ~241) -- 7.6% lower on
the means, ten observations against seven. Inside one band's half-width, so not a
demonstrated regression, but `target_value` 261.0 can no longer be called met.

Two explanations, and they call for opposite actions:

1. **a code regression** landed in the window, and it must be found and reverted;
2. **the two families were measured in different arms** -- round 51 established the
   arms differ in five flags, and the floor family's arm is *not recorded beside its
   numbers*.

## Prediction

- metric: number of changes to the prefill path in `crates/ds4_metal` since round 34
  that are **default-on**. magnitude **0**.
- reasoning: everything this session landed in that path is flagged and
  **default-off** -- `DS4_CHUNK_MADV_ASYNC` (round 41, kept off because it measured
  2.7% *worse*), `DS4_FILL_NO_READAHEAD` (round 44), plus instruments. The instruments
  were audited at ~13 microseconds against a ~100 s spread, seven orders of magnitude
  apart. **If that holds, no code change can explain 7.6% and explanation 2 wins by
  elimination.**
- falsifiers, meanings fixed now:
  - **any default-on change to the prefill path**: it is the prime suspect, this
    becomes a bisect rather than an audit, and my "all flagged, all off" claim from
    rounds 41-44 was wrong.
  - **a change to `kpi_prefill_ms.sh` itself**: then the two families were produced by
    two different *instruments*, and neither a regression nor an arm difference is the
    explanation -- the metric moved under the campaign. That would be the worst of the
    three and the easiest to miss.
  - **the floor family's seven readings cannot be dated**: then explanation 2 is
    unfalsifiable from the record, and the only honest act is to re-measure the floor
    in a named arm rather than argue about which number was right.
- not claimed: that a 7.6% gap inside the band needs a cause at all. **Ten readings
  below seven is suggestive, not significant** -- the floor family's own spread was
  4.3% peak-to-peak and this session's is 17%. The right conclusion may be that the
  floor was set from an unusually tight and unusually high family, which is what a
  7-reading mean does when the readings are consecutive.
