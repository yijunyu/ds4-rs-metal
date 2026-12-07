#!/usr/bin/env bash
# Run a device-touching command only under a GRANTED lease with enough time left.
#
# Why this exists: eleven device measurements in this campaign ran with no lease at
# all (rounds 48 and 50, found in round 56) and one ran with the lease REFUSED
# (round 65), because the acquire and the measurement sat in one shell statement list
# with no guard. `crsi device acquire` exits 1 on refusal -- that was verified -- so a
# guard works; there simply was not one. An audit of every device-executing script in
# the campaign found a lease command in none of them, including the one named for it.
#
# It also enforces the second failure: rounds 62 and 63 each started a ~22 minute run
# with ~7 minutes of lease left. A lease that expires mid-measurement is not a lease.
#
# usage: leased_run.sh <campaign> <host> <need-minutes> -- <command...>
set -u
CAMPAIGN="${1:?campaign}"; HOST="${2:?host}"; NEED="${3:?need-minutes}"; shift 3
[ "${1:-}" = "--" ] && shift
[ $# -gt 0 ] || { echo "leased_run: no command given" >&2; exit 64; }

out=$(crsi device acquire "$CAMPAIGN" --host "$HOST" --slots 1 2>&1)
rc=$?                                  # captured on the NEXT statement, not after a pipe
if [ $rc -ne 0 ]; then
  echo "leased_run: REFUSED, command not run: $out" >&2
  exit 2
fi
echo "leased_run: $out" >&2

# the acquire prints "... until <ISO8601>"; require NEED minutes of it
until_s=$(printf '%s' "$out" | sed -nE 's/.*until ([0-9T:-]+Z).*/\1/p')
if [ -n "$until_s" ]; then
  exp=$(date -j -u -f '%Y-%m-%dT%H:%M:%SZ' "$until_s" '+%s' 2>/dev/null || echo "")
  if [ -n "$exp" ]; then
    left=$(( (exp - $(date -u '+%s')) / 60 ))
    if [ "$left" -lt "$NEED" ]; then
      echo "leased_run: only ${left}m of lease left, need ${NEED}m; command not run" >&2
      exit 3
    fi
    echo "leased_run: ${left}m of lease left, need ${NEED}m -- proceeding" >&2
  else
    echo "leased_run: could not parse '$until_s'; refusing rather than guessing" >&2
    exit 4
  fi
else
  echo "leased_run: acquire printed no expiry; refusing rather than guessing" >&2
  exit 4
fi

exec "$@"
