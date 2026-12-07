#!/usr/bin/env python3
"""Read llama-bench --output json on stdin, print the mean tg rate.

Separate file on purpose: this logic was embedded as `python3 -c` inside a shell
script written through a heredoc, and the nested quoting broke it --
`r[\"avg_ts\"]` reached python as a line continuation and raised SyntaxError, so
the reader ran a 15-minute measurement and parsed nothing. Fixed 2026-12-07 by
moving it out of the quoting entirely rather than escaping it more carefully.
"""
import json, sys
rows = json.load(sys.stdin)
tg = [r for r in rows if r.get("n_gen", 0) > 0]
if not tg:
    print("MISSING no tg row in llama-bench output", file=sys.stderr)
    sys.exit(66)
print(f"{sum(r['avg_ts'] for r in tg) / len(tg):.3f}")
