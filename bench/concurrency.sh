#!/usr/bin/env bash
#How many concurrent requests can an 8-core instance actually take?
# Sweeps VUs at a fixed CPU budget and reports where latency stops being worth it.
# concurrency in flight = throughput x latency (Little's law), printed per point.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
B=http://127.0.0.1:9341
DROPIN=/etc/systemd/system/face-api.service.d
CSV=bench/results/concurrency.csv
mkdir -p bench/results
echo "vus,rps,p50_ms,p95_ms,p99_ms,fail_pct,in_flight" > "$CSV"

mkdir -p "$DROPIN"
cat > "$DROPIN/quota.conf" <<'EOF'
[Service]
CPUQuota=800%
Environment=INTRA_OP_THREADS=3
Environment=OMP_NUM_THREADS=3
EOF
systemctl daemon-reload && systemctl restart face-api
for _ in $(seq 40); do curl -sf "$B/v1/health" >/dev/null 2>&1 && break; sleep 0.5; done
echo "== 8 cores, INTRA_OP_THREADS=3, MAX_CONCURRENCY=$(systemctl show -p Environment --value face-api | grep -oP 'MAX_CONCURRENCY=\K[0-9]+')"
echo

for VUS in 2 4 8 12 16 24 32; do
  STAGE=soak MAX_VUS=$VUS SOAK_MIN=25s k6 run --quiet \
    -e STAGE=soak -e MAX_VUS=$VUS -e SOAK_MIN=25s bench/bench.js \
    > /tmp/cc-$VUS.log 2>&1
  rps=$(grep -oP 'throughput\s+\K[0-9.]+' /tmp/cc-$VUS.log | head -1)
  all=$(grep '^http (all)' /tmp/cc-$VUS.log)
  p50=$(echo "$all" | grep -oP 'p50=\K[0-9.]+')
  p95=$(echo "$all" | grep -oP 'p95=\K[0-9.]+')
  p99=$(echo "$all" | grep -oP 'p99=\K[0-9.]+')
  avg=$(echo "$all" | grep -oP 'avg=\K[0-9.]+')
  fail=$(grep -oP 'failed\s+\K[0-9.]+' /tmp/cc-$VUS.log | head -1)
  inflight=$(awk -v r="${rps:-0}" -v a="${avg:-0}" 'BEGIN{printf "%.1f", r*a/1000}')
  printf "%3s VU -> %5s req/s  p50 %7s ms  p95 %7s ms  p99 %7s ms  fail %s%%  in-flight %s\n" \
    "$VUS" "${rps:-?}" "${p50:-?}" "${p95:-?}" "${p99:-?}" "${fail:-?}" "$inflight"
  echo "$VUS,${rps:-0},${p50:-0},${p95:-0},${p99:-0},${fail:-0},$inflight" >> "$CSV"
done

echo
echo "== restore uncapped"
rm -f "$DROPIN/quota.conf"; systemctl daemon-reload; systemctl restart face-api
for _ in $(seq 40); do curl -sf "$B/v1/health" >/dev/null 2>&1 && break; sleep 0.5; done
systemctl is-active face-api
