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

"$BIN" -m "$M" -p 0 -n 128 -r 3 -o json 2>/dev/null \
  | python3 -I -c '
import json,sys
rows=json.load(sys.stdin)
tg=[r for r in rows if r.get("n_gen",0)>0]
if not tg: print("MISSING no tg row in llama-bench output",file=sys.stderr); sys.exit(66)
print(f"{sum(r[\"avg_ts\"] for r in tg)/len(tg):.3f}")
'
