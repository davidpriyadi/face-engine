#!/usr/bin/env bash
# Thread/concurrency sweep: find the point where throughput stops improving.
# Each combo rebuilds the unit env and restarts the service, then runs a short
# constant-rate load so combos are comparable.
set -uo pipefail
cd /opt/face-api || exit 1
OUT=/opt/face-api/bench/results
mkdir -p "$OUT"
# threads:concurrency pairs. "auto" leaves onnxruntime to pick (every core).
COMBOS="${COMBOS:-auto:4 2:4 3:4 4:4 6:4 3:8 6:8 3:2 6:2}"
: > "$OUT/sweep-summary.txt"

for combo in $COMBOS; do
  thr=${combo%%:*}; conc=${combo##*:}
  [ "$thr" = "auto" ] && thr=0
  tag="t${thr}-c${conc}"
  echo "=== threads=$([ "$thr" = 0 ] && echo auto || echo "$thr") concurrency=${conc}"
  install -m 0644 /opt/face-api/deploy/face-api-bench.service /etc/systemd/system/face-api.service
  sed -i "s/^Environment=MAX_CONCURRENCY=.*/Environment=MAX_CONCURRENCY=${conc}/" /etc/systemd/system/face-api.service
  if [ "$thr" = "0" ]; then
    sed -i "/^Environment=INTRA_OP_THREADS=/d" /etc/systemd/system/face-api.service
  else
    sed -i "s/^Environment=OMP_NUM_THREADS=.*/Environment=OMP_NUM_THREADS=${thr}/" /etc/systemd/system/face-api.service
    grep -q '^Environment=INTRA_OP_THREADS=' /etc/systemd/system/face-api.service \
      || sed -i "/^Environment=OMP_NUM_THREADS=/a Environment=INTRA_OP_THREADS=${thr}" /etc/systemd/system/face-api.service
    sed -i "s/^Environment=INTRA_OP_THREADS=.*/Environment=INTRA_OP_THREADS=${thr}/" /etc/systemd/system/face-api.service
  fi
  systemctl daemon-reload && systemctl restart face-api
  for _ in $(seq 1 40); do curl -fsS -m 2 localhost:9341/v1/health >/dev/null 2>&1 && break; sleep 2; done
  pid=$(systemctl show -p MainPID --value face-api)
  threads=$(ls /proc/$pid/task 2>/dev/null | wc -l)

  # Same short ramp+hold for every combo: comparable sustained throughput.
  k6 run --quiet -e STAGE=cap -e MAX_VUS="$conc" bench/bench.js \
      > "$OUT/sweep-$tag.log" 2>&1

  if ! grep -q 'throughput' "$OUT/sweep-$tag.log"; then
    echo "  !! k6 produced no summary; log tail:"; tail -5 "$OUT/sweep-$tag.log"; continue
  fi
  rps=$(grep -oP 'throughput\s+\K[0-9.]+' "$OUT/sweep-$tag.log" | head -1)
  p95=$(grep -oP 'http \(all\)\s+n=\S+\s+avg=\S+ p50=\S+ p95=\K[0-9.]+' "$OUT/sweep-$tag.log" | head -1)
  fail=$(grep -oP 'failed\s+\K[0-9.]+' "$OUT/sweep-$tag.log" | head -1)
  echo "  -> rps=$rps p95=$p95 fail=$fail% os_threads=$threads"
  echo "$tag rps=$rps p95=$p95 fail=$fail threads=$threads" >> "$OUT/sweep-summary.txt"
done

echo
echo "=== summary"
cat "$OUT/sweep-summary.txt"
