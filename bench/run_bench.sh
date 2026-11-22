#!/usr/bin/env bash
# Benchmark sweep: smoke -> load -> stress, plus a CPU sample during each run.
set -uo pipefail
cd /opt/face-api
OUT=/opt/face-api/bench/results
mkdir -p "$OUT"

sample_cpu() {   # background CPU sampler for the duration of one k6 run
  local tag=$1
  ( while :; do
      printf '%s load=%s cores_busy=%s\n' "$(date +%H:%M:%S)" \
        "$(cut -d' ' -f1 /proc/loadavg)" \
        "$(top -bn1 | awk '/^%Cpu/{print $2+$4}')"
      sleep 5
    done ) > "$OUT/cpu-$tag.log" 2>&1 &
  echo $!
}

run() {   # run <stage> <max_vus> <extra env...>
  local stage=$1 vus=$2; shift 2
  echo "=== $stage (MAX_VUS=$vus) $(date +%H:%M:%S)"
  curl -s localhost:9341/v1/health >/dev/null || { echo "SERVICE DOWN"; return 1; }
  local pid; pid=$(sample_cpu "$stage")
  env STAGE="$stage" MAX_VUS="$vus" "$@" k6 run --quiet bench/bench.js \
      > "$OUT/${stage}.log" 2>&1
  kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
  tail -22 "$OUT/${stage}.log"
  echo
}

run smoke 1
run load 16
run stress 16
run soak 8 SOAK_MIN=3m

echo "=== peak CPU sample across runs"
awk -F'cores_busy=' '{print $2}' "$OUT"/cpu-*.log | sort -n | tail -1
echo "=== service still healthy"
curl -s localhost:9341/v1/health; echo
