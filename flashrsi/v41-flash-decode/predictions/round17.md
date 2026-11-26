# Round 17 prediction (written 2026-11-26 08:22Z, BEFORE measurement)

Policy: claude-opus-5.5. Row 221 traced the stalls since 2026-11-25 14:02Z to a 29 GB
ComfyUI tenant (now gone; the host rebooted) plus Spotlight indexing on /Volumes/Data
(now disabled with mdutil -i off). No engine change since 338481f.

Protocol: one window; bench/v41_prewarm.py (cold after reboot); two single-slot served
runs, trio, separate server starts, 20 s sampler as in round 16.

Prediction:
- Both warm-up prefills < 400 s (row 218: 307 s), wired set stays > 50 GB without
  collapsing to ~3 GB, pageins small after the prewarm.
- If either run exceeds 600 s with no other tenant above 5 GB, the tenant explanation
  of row 221 is incomplete.
