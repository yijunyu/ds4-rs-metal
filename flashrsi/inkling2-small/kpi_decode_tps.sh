#!/usr/bin/env bash
# Single-stream decode tok/s for Inkling-2-Small UD-IQ2_XXS on m1u.
#
# A SKIP MUST NOT RETURN Ok. In the retired campaign a skipped parity check
# returned success and was counted as a pass, so this reader prints MISSING and
# exits non-zero rather than printing a number it did not measure.
set -u
M="${INK_SMALL:-/Volumes/Data/models/inkling-2/Inkling-2-Small-UD-IQ2_XXS/Inkling-2-Small-UD-IQ2_XXS-00001-of-00005.gguf}"
BIN="${INK_BIN:-/Users/yijun/llama-inkling-wt/build/bin/llama-bench}"
WANT_BYTES=190584243104

[ -x "$BIN" ] || { echo "MISSING binary $BIN" >&2; exit 64; }
[ -f "$M" ]   || { echo "MISSING model $M" >&2; exit 65; }

# every shard present and the whole set the right size, or this is a partial download
dir=$(dirname "$M"); have=0
for i in 1 2 3 4 5; do
  f=$(printf '%s/Inkling-2-Small-UD-IQ2_XXS-%05d-of-00005.gguf' "$dir" $i)
  [ -f "$f" ] || { echo "MISSING shard $i" >&2; exit 65; }
  have=$(( have + $(stat -f%z "$f") ))
done
if [ "$have" -ne "$WANT_BYTES" ]; then
  echo "MISSING complete set: have $have bytes, want $WANT_BYTES" >&2; exit 65
fi

# TOKEN COUNT DERIVED FROM A MEASUREMENT, not chosen for roundness. On
# 2026-12-07 this model's volume (/dev/disk8s1, USB) delivered 40 MB/s at 31 KB
# per transfer while llama.cpp page-faulted its weights in, and the header gives
# 3.15 GB of active expert weights per token. So a token costs about 79 s of
# device time here, and the original -n 128 -r 3 -- 384 tokens -- needed about
# ten hours and could not finish inside a four-hour lease.
#
# -n 8 -r 1 is about 11 minutes of generation per invocation. That is admissible
# ONLY IF the rate is flat in n, which is the open question round 2 exists to
# settle: nothing is ever resident here, so every token should cost the same,
# but "should" is not measured. Until it is, a number from this reader is a
# SHORT-RUN rate and must be labelled one.
NTOK="${INK_NTOK:-8}"
REPS="${INK_REPS:-1}"

# llama-bench's own stderr is KEPT. It was sent to /dev/null, and when a run took
# 55 minutes there was no way to tell whether it was still loading the model or
# already generating -- so the question of whether it was safe to stop could not
# be answered at all. A harness must not discard what is needed to interpret its
# own run.
ERR="${INK_ERRLOG:-/dev/stderr}"
"$BIN" -m "$M" -p 0 -n "$NTOK" -r "$REPS" -o json 2>"$ERR" \
  | python3 -I "$(dirname "$0")/parse_bench.py"
