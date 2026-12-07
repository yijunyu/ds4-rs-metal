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
# RE-ENTRY (added 2026-12-07, inkling2-small round 6). `crsi device acquire` refuses on
# ANY chip usage, and it cannot tell the holder apart from a stranger: round 6's relaunch
# was refused while THIS campaign held the slot until 20:42:48Z, because 21 GB on the chip
# belonged to another lane's llama-server that never took a lease (flashrsi/meta.jsonl,
# 2026-12-07). The pool therefore blocks only the party holding the lease. The fix is NOT
# to drop the gate: it is to let the holder re-enter its OWN grant, read from
# `crsi device status`, and to make the caller state in writing why running beside the
# observed usage does not corrupt the measurement. A speed measurement cannot honestly
# claim that; a deterministic pass/fail one can.
#
# usage: leased_run.sh <campaign> <host> <need-minutes> -- <command...>
#   env LEASE_REENTRY_REASON=<text>   required to re-enter an existing grant; recorded on stderr
set -u
CAMPAIGN="${1:?campaign}"; HOST="${2:?host}"; NEED="${3:?need-minutes}"; shift 3
[ "${1:-}" = "--" ] && shift
[ $# -gt 0 ] || { echo "leased_run: no command given" >&2; exit 64; }

REENTRY=0
out=$(crsi device acquire "$CAMPAIGN" --host "$HOST" --slots 1 2>&1)
rc=$?                                  # captured on the NEXT statement, not after a pipe
if [ $rc -ne 0 ]; then
  # Does THIS campaign already hold a slot on this host? Only then is re-entry possible.
  st=$(crsi device status --host "$HOST" 2>&1)
  mine=$(printf '%s\n' "$st" | sed -nE "s/^[[:space:]]*[0-9]+[[:space:]]+${CAMPAIGN}[[:space:]]+until[[:space:]]+([0-9T:-]+Z).*/\1/p" | head -1)
  if [ -z "$mine" ]; then
    echo "leased_run: REFUSED, command not run: $out" >&2
    echo "leased_run: and $CAMPAIGN holds no slot on $HOST, so there is nothing to re-enter:" >&2
    printf '%s\n' "$st" | sed 's/^/leased_run:   /' >&2
    exit 2
  fi
  if [ -z "${LEASE_REENTRY_REASON:-}" ]; then
    echo "leased_run: REFUSED, command not run: $out" >&2
    echo "leased_run: $CAMPAIGN DOES hold the slot until $mine, so this is re-entry, not an unleased run." >&2
    echo "leased_run: set LEASE_REENTRY_REASON to state why the observed chip usage above does not" >&2
    echo "leased_run: corrupt this measurement. A tok/s reading cannot claim that." >&2
    exit 5
  fi
  REENTRY=1
  echo "leased_run: RE-ENTRY. acquire refused with: $(printf '%s' "$out" | tr '\n' ' ')" >&2
  echo "leased_run: $CAMPAIGN holds the slot on $HOST until $mine" >&2
  echo "leased_run: reason given: $LEASE_REENTRY_REASON" >&2
  until_s="$mine"
else
  echo "leased_run: $out" >&2
  # the acquire prints "... until <ISO8601>"; require NEED minutes of it
  until_s=$(printf '%s' "$out" | sed -nE 's/.*until ([0-9T:-]+Z).*/\1/p')
fi

if [ -n "$until_s" ]; then
  exp=$(date -j -u -f '%Y-%m-%dT%H:%M:%SZ' "$until_s" '+%s' 2>/dev/null || echo "")
  if [ -n "$exp" ]; then
    left=$(( (exp - $(date -u '+%s')) / 60 ))
    if [ "$left" -lt "$NEED" ]; then
      echo "leased_run: only ${left}m of lease left, need ${NEED}m; command not run" >&2
      exit 3
    fi
    echo "leased_run: ${left}m of lease left, need ${NEED}m -- proceeding (reentry=$REENTRY)" >&2
  else
    echo "leased_run: could not parse '$until_s'; refusing rather than guessing" >&2
    exit 4
  fi
else
  echo "leased_run: acquire printed no expiry; refusing rather than guessing" >&2
  exit 4
fi

exec "$@"
