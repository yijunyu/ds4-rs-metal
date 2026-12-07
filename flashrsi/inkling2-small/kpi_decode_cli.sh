#!/usr/bin/env bash
# Single-stream decode tok/s for Inkling-2-Small UD-IQ2_XXS on m1u, measured with
# llama-cli instead of llama-bench.
#
# WHY A SECOND READER. Round 2 ran llama-bench with -n 8 -r 1 and got no number in
# 2h36m, outliving a four-hour lease. The phase trace said why: llama-bench runs a
# warmup pass AND its repetitions, and on a model that cannot be resident every
# pass re-reads the weights in full. The observed sequence was load, generate,
# re-read, generate. llama-cli does ONE pass, so it costs one load plus the tokens
# asked for.
#
# The number comes from llama-cli's own line, '[ Prompt: X t/s | Generation: Y t/s ]',
# which is the generation rate with the load excluded -- the quantity this KPI wants.
# That parse is verified: it returned 13.6 on a real Inkling-2-Mini transcript.
#
# A SKIP MUST NOT RETURN Ok: every refusal prints MISSING and exits non-zero.
set -u
M="${INK_SMALL:-/Volumes/Data/models/inkling-2/Inkling-2-Small-UD-IQ2_XXS/Inkling-2-Small-UD-IQ2_XXS-00001-of-00005.gguf}"
BIN="${INK_CLI:-/Users/yijun/llama-inkling-wt/build/bin/llama-cli}"
NTOK="${INK_NTOK:-4}"
# Extra engine flags for the round under test, e.g. --cpu-moe. Kept as a
# parameter so a round varies exactly one thing and the transcript records it.
EXTRA="${INK_EXTRA:-}"
OUT="${INK_OUT:-/dev/null}"
WANT_BYTES=190584243104

[ -x "$BIN" ] || { echo "MISSING binary $BIN" >&2; exit 64; }
[ -f "$M" ]   || { echo "MISSING model $M" >&2; exit 65; }
dir=$(dirname "$M"); have=0
for i in 1 2 3 4 5; do
  f=$(printf '%s/Inkling-2-Small-UD-IQ2_XXS-%05d-of-00005.gguf' "$dir" $i)
  [ -f "$f" ] || { echo "MISSING shard $i" >&2; exit 65; }
  have=$(( have + $(stat -f%z "$f") ))
done
[ "$have" -eq "$WANT_BYTES" ] || { echo "MISSING complete set: have $have want $WANT_BYTES" >&2; exit 65; }

# The transcript is KEPT, not piped away: round 2's phase question could only be
# answered because llama-bench's stderr had been kept, and a rate with no
# transcript behind it cannot be checked afterwards.
T=$(mktemp "${TMPDIR:-/tmp}/ink_cli.XXXXXX")
DEADLINE="${INK_DEADLINE:-3600}"

# WATCH THE TRANSCRIPT FOR ERRORS WHILE IT RUNS, do not wait for the end.
# Round 2 ran for 2h50m and only then reported that its FIRST Metal command
# buffer had failed with kIOGPUCommandBufferCallbackErrorOutOfMemory. The stderr
# had been kept and said so within seconds; nothing read it for errors, only for
# phase. An engine failure must be reported in a minute, not in three hours.
#
# The process is NOT killed on failure: a run page-faulting over USB sits in
# uninterruptible wait and cannot be signalled. The reader returns; the process
# is left to exit on its own. Wait on the artifact, never on the pid.
"$BIN" -m "$M" -st -p "Count from one to twenty." --temp 0 -s 1 -n "$NTOK" --no-warmup $EXTRA > "$T" 2>&1 &
pid=$!
waited=0
while :; do
  if /usr/bin/grep -qE 'Insufficient Memory|OutOfMemory|failed to run|error state from a previous' "$T" 2>/dev/null; then
    echo "MISSING engine failure: $(/usr/bin/grep -m1 -E 'Insufficient Memory|OutOfMemory|failed to run' "$T")" >&2
    echo "MISSING transcript kept at $T; process $pid left running (it cannot be signalled in uninterruptible wait)" >&2
    exit 67
  fi
  /usr/bin/grep -qE 'Generation:[[:space:]]*[0-9.]+[[:space:]]*t/s' "$T" 2>/dev/null && break
  kill -0 "$pid" 2>/dev/null || break
  [ "$waited" -ge "$DEADLINE" ] && { echo "MISSING deadline ${DEADLINE}s passed with no rate and no error; transcript $T" >&2; exit 68; }
  sleep 10; waited=$(( waited + 10 ))
done
rc=0                      # captured on its own statement, never after a pipe
[ "$OUT" != "/dev/null" ] && cp "$T" "$OUT"
tps=$(/usr/bin/sed -nE 's/.*Generation:[[:space:]]*([0-9.]+)[[:space:]]*t\/s.*/\1/p' "$T" | /usr/bin/tail -1)
if [ -z "$tps" ]; then
  echo "MISSING no Generation line in the transcript (llama-cli rc=$rc, transcript $T)" >&2
  exit 66
fi
echo "$tps"
