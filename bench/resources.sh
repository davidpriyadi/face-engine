#!/usr/bin/env bash
# Accurate resource profile.
# - CPU is measured as a delta of /proc/<pid>/stat over a window, not ps %cpu
#   (which is the average since process start and therefore useless at idle).
# - Per-core sampling is started BEFORE the load and stopped AFTER it.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
B=http://127.0.0.1:9341
PID=$(systemctl show -p MainPID --value face-api)
HZ=$(getconf CLK_TCK)
echo "service pid $PID, CLK_TCK=$HZ, cores=$(nproc)"

cpu_ticks() { awk '{print $14+$15}' /proc/$PID/stat; }
rss_mb() { awk '/VmRSS/{printf "%.1f", $2/1024}' /proc/$PID/status; }
thr() { ls /proc/$PID/task | wc -l; }

# instantaneous CPU: ticks consumed over N seconds / (N * HZ) * 100
measure_cpu() {   # measure_cpu <seconds>
  local secs=$1 a b
  a=$(cpu_ticks); sleep "$secs"; b=$(cpu_ticks)
  echo "$(awk -v a="$a" -v b="$b" -v s="$secs" -v hz="$HZ" \
    'BEGIN{printf "%.1f", (b-a)/hz/s*100}')"
}

echo
echo "=== IDLE (5s window)"
echo "  CPU       $(measure_cpu 5) % of one core"
echo "  RSS       $(rss_mb) MB"
echo "  threads   $(thr)"
echo "  peak RSS since start: $(awk '/VmHWM/{printf "%.1f", $2/1024}' /proc/$PID/status) MB"
free -m | awk 'NR==2 {printf "  host RAM  used %s MB / total %s MB, available %s MB\n", $3, $2, $7}'

echo
echo "=== per-endpoint peak CPU/RAM (8 VU, sustained ~25s each)"
for ep in detect embeddings compare; do
  ( ONLY="$ep" STAGE=soak MAX_VUS=8 SOAK_MIN=25s k6 run --quiet \
      -e STAGE=soak -e MAX_VUS=8 -e SOAK_MIN=25s -e ONLY="$ep" \
      bench/bench.js > /tmp/rp-$ep.log 2>&1 ) &
  loader=$!
  peak_rss=0; peak_cpu=0; peak_thr=0
  sleep 6                                  # skip the ramp-up
  a=$(cpu_ticks); t0=$(date +%s)
  while kill -0 $loader 2>/dev/null; do
    r=$(rss_mb); t=$(thr)
    awk -v x="$r" -v y="$peak_rss" 'BEGIN{exit !(x>y)}' && peak_rss=$r
    [ "$t" -gt "$peak_thr" ] && peak_thr=$t
    sleep 1
  done
  b=$(cpu_ticks); t1=$(date +%s)
  cpu=$(awk -v a="$a" -v b="$b" -v s="$((t1-t0))" -v hz="$HZ" 'BEGIN{printf "%.1f", (b-a)/hz/s*100}')
  rps=$(grep -oP 'throughput\s+\K[0-9.]+' /tmp/rp-$ep.log | head -1)
  fail=$(grep -oP 'failed\s+\K[0-9.]+' /tmp/rp-$ep.log | head -1)
  printf "  %-11s %6s req/s | CPU %6s%% (%4.1f cores) | RSS %7s MB | threads %s | fail %s%%\n" \
    "$ep" "${rps:-?}" "$cpu" "$(awk -v c="$cpu" 'BEGIN{print c/100}')" \
    "${peak_rss:-?}" "$peak_thr" "${fail:-?}"
done

echo
echo "=== per-core utilisation during 15s sustained detect load"
( ONLY=detect STAGE=soak MAX_VUS=8 SOAK_MIN=15s k6 run --quiet \
    -e STAGE=soak -e MAX_VUS=8 -e SOAK_MIN=15s -e ONLY=detect \
    bench/bench.js > /tmp/rp-core.log 2>&1 ) &
loader=$!
sleep 4
mpstat -P ALL 5 2 2>/dev/null | awk '/^Average/ && $2 ~ /^[0-9]+$/ {
  busy = 100 - $NF
  printf "  cpu%-3s %5.1f%%\n", $2, busy
  if (busy > 50) hot++
  n++
} END { printf "  -> cores >50%% busy: %d of %d sampled\n", hot+0, n+0 }'
wait $loader
grep -oP 'throughput\s+\K[0-9.]+' /tmp/rp-core.log | head -1 | xargs -I{} echo "  throughput during sample: {} req/s"

echo
echo "=== AFTER (10s settle)"
sleep 10
echo "  CPU       $(measure_cpu 5) % of one core"
echo "  RSS       $(rss_mb) MB  (peak $(awk '/VmHWM/{printf "%.1f", $2/1024}' /proc/$PID/status) MB)"
echo "  threads   $(thr)"
systemctl is-active face-api
