#!/bin/sh
# Link v41_ref_dump against a built ds4 checkout (default: the bridge's pin).
# Build its objects first:  cd $UP && make ds4
set -eu
UP="${DS4_V41_UPSTREAM_DIR:-$HOME/work/ds4-main-8db1d1d}"
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${1:-$UP/v41_ref_dump}"

# The OBJECTS come from $UP; the first argument only says where to WRITE the
# binary. Passing an output path inside the tap worktree while leaving
# DS4_V41_UPSTREAM_DIR unset silently links the PRISTINE tree's objects and
# produces a binary with no taps in it: it runs, prints the right logits, and
# writes no tap file at all. That cost a debugging cycle, so refuse it.
out_dir="$(cd "$(dirname "$OUT")" && pwd)"
up_dir="$(cd "$UP" && pwd)"
if [ "$out_dir" != "$up_dir" ]; then
  echo "build.sh: writing the binary to $out_dir but linking objects from $up_dir." >&2
  echo "          Set DS4_V41_UPSTREAM_DIR=$out_dir if that is the tree you built," >&2
  echo "          or set V41_REF_ALLOW_SPLIT=1 if the split is deliberate." >&2
  [ "${V41_REF_ALLOW_SPLIT:-0}" = 1 ] || exit 2
fi
cc -O3 -ffast-math -Wall -std=c99 -I"$UP" -c "$HERE/v41_ref_dump.c" -o "$OUT.o"
cc -O3 -o "$OUT" "$OUT.o" \
  "$UP/ds4.o" "$UP/ds4_image.o" "$UP/ds4_distributed.o" "$UP/ds4_tp.o" "$UP/ds4_ssd.o" \
  "$UP/ds4_metal.o" "$UP/ds4_layer_pack.o" "$UP/ds4_engram.o" \
  -lm -pthread -framework Foundation -framework Metal
echo "$OUT"
