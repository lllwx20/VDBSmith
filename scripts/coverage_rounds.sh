#!/usr/bin/env bash
# Run one workload N times, one instrumented-server lifecycle per round, and report cumulative
# coverage after each round -- the data a saturation curve needs.
#
# Why a restart per round: Go flushes its coverage counters when the process exits, so a
# long-running server accumulates every round into one heap, and a per-round curve is impossible
# without a lifecycle boundary. Restarting also keeps each round attributable to that round alone.
#
# Two things must be true before this produces anything meaningful:
#   1. the server binary was built with `go build -cover`, and it inherits GOCOVERDIR from this
#      script (the default `pid` mode exports it; see the note below for systemd/docker);
#   2. the workload actually talks to that instance (curl check after startup will tell you).
#
# Run from the querygen-framework directory, so `scripts/analyze_go_coverage.py` is importable.
#
# Replace these for your deployment (or export them before calling):
#   MILVUS_START   command that starts the server in the foreground
#   WORKLOAD       one round of load; %ROUND% is substituted
#   ROUNDS         number of rounds
# For systemd/docker, set GOCOVERDIR in the unit/compose instead, and edit start/stop_server().
set -uo pipefail

MILVUS_START="${MILVUS_START:-./milvus run standalone}"
WORKLOAD="${WORKLOAD:-python -m vdbfuzz.run -i templates -o output/round-%ROUND% -t http://127.0.0.1:19530 -vdb milvus -n 10 --reset-history}"
TARGET="${TARGET:-http://127.0.0.1:19530}"
ROUNDS="${ROUNDS:-10}"
READY_WAIT="${READY_WAIT:-45}"
OUTDIR="${OUTDIR:-$PWD/coverage-rounds}"

mkdir -p "$OUTDIR"
CSV="$OUTDIR/rounds.csv"
echo "round,covdir,statements,covered,percent" > "$CSV"

SERVER_PID=""

start_server() {  # $1 = GOCOVERDIR
  export GOCOVERDIR="$1"
  $MILVUS_START >/dev/null 2>&1 &
  SERVER_PID=$!
}

stop_server() {
  [ -n "$SERVER_PID" ] || return 0
  kill -TERM "$SERVER_PID" 2>/dev/null
  wait "$SERVER_PID" 2>/dev/null
  SERVER_PID=""
}

coverage_of() {  # $1 = profile path -> "statements covered percent"
  python -c '
import pathlib, sys
sys.path.insert(0, "scripts")
from analyze_go_coverage import load_profile
_, blocks = load_profile(pathlib.Path(sys.argv[1]))
total = sum(b.statements for b in blocks)
covered = sum(b.statements for b in blocks if b.count > 0)
print(total, covered, ("%.2f" % (100.0 * covered / total)) if total else "0")
' "$1"
}

for round in $(seq 1 "$ROUNDS"); do
  covdir="$OUTDIR/cov-round-$round"
  rm -rf "$covdir"; mkdir -p "$covdir"
  echo "== round $round  GOCOVERDIR=$covdir"

  start_server "$covdir"
  sleep "$READY_WAIT"
  if ! curl -s -o /dev/null -X POST "$TARGET/v2/vectordb/collections/list" -d '{}'; then
    echo "   WARNING: $TARGET did not answer; this round may collect nothing"
  fi

  cmd="${WORKLOAD//%ROUND%/$round}"
  echo "   workload: $cmd"
  eval "$cmd"

  stop_server
  counters=$(ls "$covdir" 2>/dev/null | grep -c '^covcounters' || true)
  if [ "$counters" -eq 0 ]; then
    echo "   !! no covcounters in $covdir -- the server did not exit cleanly; round skipped"
    continue
  fi

  # Cumulative coverage over rounds 1..round. `covdata merge` requires every input to come from
  # the same binary, which the restart policy guarantees.
  acc=""
  for k in $(seq 1 "$round"); do acc="${acc:+$acc,}$OUTDIR/cov-round-$k"; done
  merged="$OUTDIR/cov-cumulative-$round"
  rm -rf "$merged"
  if ! go tool covdata merge -i="$acc" -o="$merged"; then
    echo "   !! merge failed for round $round"; continue
  fi
  profile="$OUTDIR/profile-round-$round.txt"
  if ! go tool covdata textfmt -i="$merged" -o "$profile"; then
    echo "   !! textfmt failed for round $round"; continue
  fi

  read -r total covered percent <<< "$(coverage_of "$profile")"
  if [ -z "${total:-}" ]; then
    echo "   !! could not compute coverage for round $round"; continue
  fi
  echo "$round,$covdir,$total,$covered,$percent" >> "$CSV"
  echo "   cumulative coverage: $covered/$total = $percent%"
done

echo
echo "wrote $CSV  (percent column = cumulative coverage after that round: that is the curve)"
echo "per-package detail for the final round:"
echo "  go tool covdata percent -i=$OUTDIR/cov-cumulative-$ROUNDS | head"
