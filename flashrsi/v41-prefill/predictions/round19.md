# v41-prefill round 19 -- prediction (written before measuring, 2026-12-06 11:50Z)

## Cause (from round 18)
Round 18 read 254.7 with DS4_MXFP4_MM_ID=1. The number it improves on, -64.3,
was measured on 2026-12-05 in round 10's ABBA, on a different day and a
different page-cache state. A cross-day comparison cannot attribute the move to
the flag, and this repository has been burnt by exactly that: the A/B memory
entries include a lever that inverted when measured within one process and a
first arm that absorbed the warm-up ramp.

## Action
A paired same-session A/B, counterbalanced in time as ABA: arm A is
DS4_MXFP4_MM_ID=0 (the per-token fallback), arm B is DS4_MXFP4_MM_ID=1, then A
again. Same reader, same frozen benchmark, same slots, one server start per arm.
ABA rather than ABBA because the A arm runs the per-token path (round 10:
574-634 s of prefill alone, round 12: a 1779.6 s request), so four arms do not
fit the device lease; ABA still brackets B in time, so a monotone drift cannot
explain B being lower than both A readings.

## Prediction
- Both A arms read UNDER +150 (prefill over ~400 ms/token): the per-token path
  streams 167.7 GB of experts per prefill at ~271 MB/s, measured three times in
  round 10.
- B reads near +255, reproducing round 18 within the harness's own 10-20%
  half-hour drift band (so +205 to +280).
- B lies OUTSIDE the spread of the two A readings, and the A-to-B gap is larger
  than the A1-to-A2 gap. That is the claim with teeth; it is what attribution
  needs and what round 18 does not have.
- falsifiers:
  - the A arms read near B (then the flag is not the cause, round 18's 254.7 is
    a day/page-cache effect, and the campaign's whole chunked-prefill thesis
    needs re-opening);
  - |A1 - A2| exceeds |A_mean - B| (then the instrument's own drift swamps the
    lever and no attribution is possible from this design);
  - any arm fails to bind or times out (then the round is partial and reports
    the arms it got, with the missing arm named).
