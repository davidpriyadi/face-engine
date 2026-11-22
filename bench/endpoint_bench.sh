#!/usr/bin/env bash
# Capacity per endpoint, one at a time. Answers "how many /v1/embeddings per second
# can this box serve" instead of the average of a mixed workload.
#
# Portable: no hardcoded install path, no systemd dependency. Thread and concurrency
# settings are reported as-is; changing them is the caller's job (deploy/install_service.sh
# on this host, or the unit file on a benchmark host).
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1     # repo root, wherever it was cloned
OUT="$PWD/bench/results"
mkdir -p "$OUT"
CONC="${CONC:-8}"
B="${BASE:-http://127.0.0.1:9341}"

echo "config: base=$B concurrency=$CONC"
curl -fsS -m 5 "$B/v1/health" >/dev/null 2>&1 || { echo "service not reachable at $B"; exit 1; }
curl -s "$B/v1/system" | python3 -c "
import json,sys; m=json.load(sys.stdin)['model']
print('  provider:', m['provider'],
      '| intra_op_threads:', m['intra_op_threads'],
      '| max_concurrency:', m['concurrency']['max_concurrency'],
      '| liveness:', m['liveness']['enabled'])"

FAILED=0
for ep in detect embeddings compare; do
  echo
  echo "############ $ep only"
  ONLY="$ep" STAGE=cap MAX_VUS="$CONC" k6 run --quiet \
      -e STAGE=cap -e MAX_VUS="$CONC" -e ONLY="$ep" -e BASE="$B" bench/bench.js \
      > "$OUT/only-$ep.log" 2>&1
  if ! grep -q '^throughput' "$OUT/only-$ep.log"; then
    echo "  !! k6 produced no summary, see $OUT/only-$ep.log"
    tail -5 "$OUT/only-$ep.log"; FAILED=1; continue
  fi
  # A failing run reports a huge rps with 0ms latency; never print that as capacity.
  fail=$(grep -oP '^failed\s+\K[0-9.]+' "$OUT/only-$ep.log" | head -1)
  if [ "${fail%.*}" -ge 1 ] 2>/dev/null || awk -v f="${fail:-0}" 'BEGIN{exit !(f+0 >= 1)}'; then
    echo "  !! ${fail}% requests failed - this is NOT a capacity number"
    tail -5 "$OUT/only-$ep.log"; FAILED=1; continue
  fi
  sed -n '/=== stage/,$p' "$OUT/only-$ep.log" | grep -vE '^$' | grep -v 'level=error'
done

echo
echo "############ sequential single-request latency"
bash bench/latency.sh

echo
echo "############ summary"
for ep in detect embeddings compare; do
  rps=$(grep -oP '^throughput\s+\K[0-9.]+' "$OUT/only-$ep.log" | head -1)
  key=$ep; [ "$ep" = embeddings ] && key=embeddings
  p50=$(grep -oP "^${key}\s+n=\S+\s+avg=\S+ p50=\K[0-9.]+" "$OUT/only-$ep.log" | head -1)
  printf "  %-11s %6s req/s   p50 %8s ms\n" "$ep" "${rps:-?}" "${p50:-?}"
done
[ "$FAILED" -eq 1 ] && { echo; echo "one or more endpoints failed - numbers above are not usable"; exit 1; }
exit 0
