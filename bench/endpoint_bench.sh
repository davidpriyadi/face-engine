#!/usr/bin/env bash
# Capacity per endpoint, one at a time. Answers "how many /v1/embeddings per second
# can this box serve" instead of the average of a mixed workload.
set -uo pipefail
cd /opt/face-api || exit 1
OUT=/opt/face-api/bench/results
mkdir -p "$OUT"
THREADS="${THREADS:-3}"
CONC="${CONC:-8}"

install -m 0644 /opt/face-api/deploy/face-api-bench.service /etc/systemd/system/face-api.service
sed -i "s/^Environment=MAX_CONCURRENCY=.*/Environment=MAX_CONCURRENCY=${CONC}/" /etc/systemd/system/face-api.service
sed -i "s/^Environment=OMP_NUM_THREADS=.*/Environment=OMP_NUM_THREADS=${THREADS}/" /etc/systemd/system/face-api.service
grep -q '^Environment=INTRA_OP_THREADS=' /etc/systemd/system/face-api.service \
  || sed -i "/^Environment=OMP_NUM_THREADS=/a Environment=INTRA_OP_THREADS=${THREADS}" /etc/systemd/system/face-api.service
sed -i "s/^Environment=INTRA_OP_THREADS=.*/Environment=INTRA_OP_THREADS=${THREADS}/" /etc/systemd/system/face-api.service
systemctl daemon-reload && systemctl restart face-api
for _ in $(seq 1 40); do curl -fsS -m 2 localhost:9341/v1/health >/dev/null 2>&1 && break; sleep 2; done
echo "config: threads=$THREADS concurrency=$CONC"
curl -s localhost:9341/v1/system | python3 -c "
import json,sys; m=json.load(sys.stdin)['model']
print('  intra_op_threads:', m['intra_op_threads'], '| max_concurrency:', m['concurrency']['max_concurrency'],
      '| liveness:', m['liveness']['enabled'])"

for ep in embeddings detect compare; do
  echo
  echo "############ $ep only"
  curl -s -o /dev/null localhost:9341/v1/health
  ONLY="$ep" STAGE=cap MAX_VUS="$CONC" k6 run --quiet \
      -e STAGE=cap -e MAX_VUS="$CONC" -e ONLY="$ep" bench/bench.js \
      > "$OUT/only-$ep.log" 2>&1
  sed -n '/=== stage/,$p' "$OUT/only-$ep.log" | grep -vE '^$'
done

echo
echo "############ sequential single-request latency"
bash bench/latency.sh

echo
echo "############ summary"
for ep in embeddings detect compare; do
  rps=$(grep -oP 'throughput\s+\K[0-9.]+' "$OUT/only-$ep.log" | head -1)
  p50=$(grep -oP "$( [ "$ep" = detect ] && echo 'detect' || ([ "$ep" = compare ] && echo 'compare' || echo 'embeddings'))\s+n=\S+\s+avg=\S+ p50=\K[0-9.]+" "$OUT/only-$ep.log" | head -1)
  printf "  %-11s %6s req/s   p50 %8s ms\n" "$ep" "${rps:-?}" "${p50:-?}"
done
