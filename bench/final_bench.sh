#!/usr/bin/env bash
# Final benchmark suite at the configuration the sweep picked.
# Sweep result: INTRA_OP_THREADS=3 + MAX_CONCURRENCY=8 was the throughput knee
# (9.02 rps vs 4.92 auto). More threads per session starved the other requests.
set -uo pipefail
cd /opt/face-api || exit 1
OUT=/opt/face-api/bench/results
mkdir -p "$OUT"
THREADS="${THREADS:-3}"
CONC="${CONC:-8}"

install -m 0644 /opt/face-api/deploy/face-api-bench.service /etc/systemd/system/face-api.service
sed -i "s/^Environment=MAX_CONCURRENCY=.*/Environment=MAX_CONCURRENCY=${CONC}/" /etc/systemd/system/face-api.service
sed -i "s/^Environment=OMP_NUM_THREADS=.*/Environment=OMP_NUM_THREADS=${THREADS}/" /etc/systemd/system/face-api.service
sed -i "/^Environment=INTRA_OP_THREADS=/d" /etc/systemd/system/face-api.service
sed -i "/^Environment=OMP_NUM_THREADS=/a Environment=INTRA_OP_THREADS=${THREADS}" /etc/systemd/system/face-api.service
systemctl daemon-reload && systemctl restart face-api
for _ in $(seq 1 40); do curl -fsS -m 2 localhost:9341/v1/health >/dev/null 2>&1 && break; sleep 2; done
echo "config: threads=$THREADS concurrency=$CONC"
curl -s localhost:9341/v1/system | python3 -c "
import json,sys
d=json.load(sys.stdin)
m=d['model']
print('  intra_op_threads:', m['intra_op_threads'])
print('  max_concurrency :', m['concurrency']['max_concurrency'])
print('  liveness        :', m['liveness'])
print('  os threads      :', end=' ')
"
pid=$(systemctl show -p MainPID --value face-api); ls /proc/$pid/task | wc -l

sample() {  # background CPU/RAM sampler
  local tag=$1
  ( while :; do
      printf '%s load=%s cpu_busy=%s%% rss_mb=%s\n' "$(date +%H:%M:%S)" \
        "$(cut -d' ' -f1 /proc/loadavg)" \
        "$(top -bn1 | awk '/^%Cpu/{s=$2+$4} END{print s}')" \
        "$(awk '/VmRSS/{printf "%d", $2/1024}' /proc/$(systemctl show -p MainPID --value face-api)/status 2>/dev/null)"
      sleep 5
    done ) > "$OUT/rus-$tag.log" 2>&1 &
  echo $!
}

run() {
  local stage=$1; shift
  echo "=== $stage $(date +%H:%M:%S)"
  local pid; pid=$(sample "$stage")
  env STAGE="$stage" "$@" k6 run --quiet bench/bench.js > "$OUT/final-$stage.log" 2>&1
  kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
  sed -n '/=== stage/,$p' "$OUT/final-$stage.log" | grep -v '^$'
  echo
}

run smoke MAX_VUS=1 SMOKE_DURATION=20s
run load MAX_VUS="$CONC"
run stress MAX_VUS="$CONC"
run soak MAX_VUS=4 SOAK_MIN=3m

echo "=== resource envelope (all runs)"
cat "$OUT"/rus-*.log | awk -F'cpu_busy=' '{split($2,a,"%"); if(a[1]>maxc)maxc=a[1]} END{print "peak CPU busy:", maxc"%"}'
cat "$OUT"/rus-*.log | awk -F'rss_mb=' '{if($2>maxr)maxr=$2} END{print "peak RSS:", maxr"MB"}'
echo "=== service healthy after soak"
curl -s localhost:9341/v1/health; echo
echo "=== zero 5xx check"
grep -c "'5" "$OUT"/final-*.log 2>/dev/null | head -5 || echo "none"
