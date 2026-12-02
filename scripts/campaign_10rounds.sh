#!/usr/bin/env bash
# Ten-round comparison between VDBSmith and VDBFuzz on one instrumented Milvus build.
#
# The design has three non-negotiables, each learned from a measurement that went wrong:
#
#   1. one process lifecycle per round. Go flushes coverage counters at exit, so a server that
#      stays up accumulates every round into one heap and no per-round curve exists.
#   2. one fixed starting state (S0) before every round. A leftover collection changes which
#      queries fail before reaching the engine; the same workload measured 15.3% and 16.9% only
#      because the collection set differed.
#   3. interleaved rounds (A, B, A, B ...). Machine drift then hits both tools equally instead of
#      landing on whichever tool ran second.
#
# Run from the querygen-framework directory, on the host that runs Milvus. Replace the variables
# in the first block for your deployment; nothing below them is deployment-specific except
# `start_server`/`stop_server`, which assume a foreground binary you can kill with SIGTERM.
set -uo pipefail

# ---- deployment variables ----------------------------------------------------------------
MILVUS_START="${MILVUS_START:-./milvus run standalone}"
TARGET="${TARGET:-http://127.0.0.1:19530}"
CONF="${CONF:-milvus_config_m4.json}"          # must point at TARGET and at the S0 collection
RUN_CONFIG="${RUN_CONFIG:-run_config.search_chaos_combo_m4.json}"
COUNT="${COUNT:-2000}"                          # queries per VDBSmith round
SEED_BASE="${SEED_BASE:-5000}"                  # round k uses seed SEED_BASE+k
ROUNDS="${ROUNDS:-10}"
KEEP="${KEEP:-vdbfuzz_m4}"                      # the S0 allowlist
OUT="${OUT:-$PWD/output/campaign}"
COVDIR_ROOT="${COVDIR_ROOT:-$PWD/coverage-campaign}"
READY_WAIT="${READY_WAIT:-45}"
# ------------------------------------------------------------------------------------------

mkdir -p "$OUT" "$COVDIR_ROOT"
SERVER_PID=""

start_server() {                       # $1 = GOCOVERDIR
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

wait_ready() {                         # the REST endpoint, not the gRPC port
  for _ in $(seq 1 $((READY_WAIT / 2))); do
    if curl -s -o /dev/null -X POST "$TARGET/v2/vectordb/collections/list" -d '{}'; then
      return 0
    fi
    sleep 2
  done
  return 1
}

reset_state() {
  python scripts/reset_collections.py --config "$CONF" --keep "$KEEP" --yes
}

measure() {                            # $1 = tool, $2 = round -> appends to the tool's csv
  local tool="$1" round="$2" acc="" merged profile row
  for k in $(seq 1 "$round"); do acc="${acc:+$acc,}$COVDIR_ROOT/cov-$tool-r$k"; done
  merged="$COVDIR_ROOT/cumulative-$tool-r$round"
  rm -rf "$merged"
  go tool covdata merge -i="$acc" -o="$merged" || { echo "   !! merge failed"; return 1; }
  profile="$COVDIR_ROOT/profile-$tool-r$round.txt"
  go tool covdata textfmt -i="$merged" -o "$profile" || { echo "   !! textfmt failed"; return 1; }
  row=$(python - "$profile" <<'PY'
import pathlib, sys
sys.path.insert(0, "scripts")
from analyze_go_coverage import load_profile
_, blocks = load_profile(pathlib.Path(sys.argv[1]))
total = sum(b.statements for b in blocks)
covered = sum(b.statements for b in blocks if b.count > 0)
print(f"{total},{covered},{100.0 * covered / total:.2f}" if total else "")
PY
)
  [ -n "$row" ] || { echo "   !! coverage parse failed"; return 1; }
  echo "$round,$row" >> "$OUT/rounds-$tool.csv"
  echo "   $tool cumulative: $row"
}

run_vdbsmith() {                       # $1 = round
  python -m vdbsmith --run-config "$RUN_CONFIG" \
    --config "$CONF" --target "$TARGET" \
    --count "$COUNT" --seed "$((SEED_BASE + $1))" \
    --output-dir "$OUT/runs/vdbsmith-r$1"
}

run_vdbfuzz() {                        # $1 = round
  # -n is forwarded to every template, but the shipped templates never read it: the request
  # count per round is the sum of their baked-in test_count. --reset-history is mandatory,
  # otherwise rounds 2..N skip every template and the curve would flatten for the wrong reason.
  python -m vdbfuzz.run -i templates -o "$OUT/runs/vdbfuzz-r$1" \
    -t "$TARGET" -vdb milvus -n 10 --reset-history
}

one_round() {                          # $1 = tool, $2 = round
  local tool="$1" round="$2" covdir="$COVDIR_ROOT/cov-$1-r$2"
  echo "== round $round / $tool"
  rm -rf "$covdir"; mkdir -p "$covdir"
  start_server "$covdir"
  if ! wait_ready; then
    echo "   !! server not ready, aborting round"; stop_server; return 1
  fi
  reset_state
  if [ "$tool" = "vdbsmith" ]; then run_vdbsmith "$round"; else run_vdbfuzz "$round"; fi
  stop_server
  if [ "$(ls "$covdir" 2>/dev/null | grep -c '^covcounters')" -eq 0 ]; then
    echo "   !! no covcounters -- the server did not exit cleanly; round skipped"
    return 1
  fi
  measure "$tool" "$round"
}

echo "rounds=$ROUNDS count=$COUNT target=$TARGET keep=$KEEP"
echo "round,total,covered,percent" > "$OUT/rounds-vdbsmith.csv"
echo "round,total,covered,percent" > "$OUT/rounds-vdbfuzz.csv"

for round in $(seq 1 "$ROUNDS"); do
  one_round vdbsmith "$round"
  one_round vdbfuzz  "$round"
done

echo
echo "curves (round | vdbsmith total,covered,pct | vdbfuzz total,covered,pct):"
paste -d'|' "$OUT/rounds-vdbsmith.csv" "$OUT/rounds-vdbfuzz.csv" 2>/dev/null | tail -n +2

echo
echo "final block-level comparison (merged rounds 1..$ROUNDS per tool):"
go tool covdata textfmt -i="$COVDIR_ROOT/cumulative-vdbsmith-r$ROUNDS" -o "$OUT/final-vdbsmith.txt"
go tool covdata textfmt -i="$COVDIR_ROOT/cumulative-vdbfuzz-r$ROUNDS"  -o "$OUT/final-vdbfuzz.txt"
python scripts/coverage_diff.py \
  --a "$OUT/final-vdbsmith.txt" --b "$OUT/final-vdbfuzz.txt" \
  --a-label VDBSmith --b-label VDBFuzz --out "$OUT"
