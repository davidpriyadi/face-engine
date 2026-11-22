#!/usr/bin/env bash
# Find the minimum useful CPU budget for one instance.
# Caps the service to N cores via systemd CPUQuota, sweeps INTRA_OP_THREADS,
# and measures mixed-endpoint throughput. Answers "how small a box can I buy".
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
B=http://127.0.0.1:9341
UNIT=/etc/systemd/system/face-api.service
HZ=$(getconf CLK_TCK)
DROPIN=/etc/systemd/system/face-api.service.d
mkdir -p "$DROPIN"
CSV=bench/results/cpu-budget.csv
mkdir -p bench/results
echo "cores,threads,vus,rps,p50_ms,p95_ms,fail_pct,cpu_pct" > "$CSV"

pid() { systemctl show -p MainPID --value face-api; }
ticks() { awk '{print $14+$15}' /proc/$(pid)/stat; }

set_budget() {   # set_budget <cores> <threads>
  cat > "$DROPIN/quota.conf" <<EOF
[Service]
CPUQuota=$(( $1 * 100 ))%
Environment=INTRA_OP_THREADS=$2
Environment=OMP_NUM_THREADS=$2
EOF
  systemctl daemon-reload
  systemctl restart face-api
  for _ in $(seq 40); do
    curl -sf "$B/v1/health" >/dev/null 2>&1 && return 0
    sleep 0.5
  done
  echo "  !! service did not come up"; return 1
}

echo "=== baseline (no cap, 12 cores, threads=3)"
rm -f "$DROPIN/quota.conf"; systemctl daemon-reload; systemctl restart face-api
sleep 3
for _ in $(seq 40); do curl -sf "$B/v1/health" >/dev/null 2>&1 && break; sleep 0.5; done

for CORES in 12 8 6 4 3 2; do
  for THR in 2 3 4; do
    [ "$THR" -ge "$CORES" ] && continue
    [ "$CORES" -eq 3 ] && [ "$THR" -eq 3 ] && continue
    set_budget "$CORES" "$THR" || continue

    ( STAGE=soak MAX_VUS=8 SOAK_MIN=25s k6 run --quiet \
        -e STAGE=soak -e MAX_VUS=8 -e SOAK_MIN=25s bench/bench.js \
        > /tmp/cb-$CORES-$THR.log 2>&1 ) &
    loader=$!
    sleep 5
    a=$(ticks); t0=$(date +%s)
    while kill -0 $loader 2>/dev/null; do sleep 1; done
    b=$(ticks); t1=$(date +%s)
    cpu=$(awk -v a="$a" -v b="$b" -v s="$((t1-t0))" -v hz="$HZ" 'BEGIN{printf "%.1f", (b-a)/hz/s*100}')

    rps=$(grep -oP 'throughput\s+\K[0-9.]+' /tmp/cb-$CORES-$THR.log | head -1)
    all=$(grep '^http (all)' /tmp/cb-$CORES-$THR.log)
    p50=$(echo "$all" | grep -oP 'p50=\K[0-9.]+' | head -1)
    p95=$(echo "$all" | grep -oP 'p95=\K[0-9.]+' | head -1)
    fail=$(grep -oP 'failed\s+\K[0-9.]+' /tmp/cb-$CORES-$THR.log | head -1)
    printf "%2s cores / %s thr -> %6s req/s  p50 %6s ms  p95 %6s ms  fail %s%%  cpu %s%%\n" \
      "$CORES" "$THR" "${rps:-?}" "${p50:-?}" "${p95:-?}" "${fail:-?}" "$cpu"
    echo "$CORES,$THR,8,${rps:-0},${p50:-0},${p95:-0},${fail:-0},$cpu" >> "$CSV"
  done
done

echo
echo "=== restore uncapped config (threads=3)"
rm -f "$DROPIN/quota.conf"; systemctl daemon-reload; systemctl restart face-api
for _ in $(seq 40); do curl -sf "$B/v1/health" >/dev/null 2>&1 && break; sleep 0.5; done
systemctl is-active face-api
echo
echo "=== csv"; cat "$CSV"
