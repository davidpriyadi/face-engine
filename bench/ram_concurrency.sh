#!/usr/bin/env bash
# RAM cost per concurrency level. Does memory scale with concurrent requests,
# or is it flat (one shared arena + fixed model weights)?
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
B=http://127.0.0.1:9341
PID=$(systemctl show -p MainPID --value face-api)
CSV=bench/results/ram-concurrency.csv
mkdir -p bench/results
echo "vus,rss_idle_mb,rss_peak_mb,rss_delta_mb,hwm_mb,threads,rps,in_flight,mb_per_inflight" > "$CSV"

rss() { awk '/VmRSS/{printf "%.0f", $2/1024}' /proc/$PID/status; }
hwm() { awk '/VmHWM/{printf "%.0f", $2/1024}' /proc/$PID/status; }
thr() { ls /proc/$PID/task | wc -l; }

echo "pid $PID"
BASE=$(rss)
echo "baseline idle RSS ${BASE} MB, HWM $(hwm) MB, threads $(thr)"
# reset HWM to current RSS so per-level peaks are meaningful
echo 5 > /proc/sys/vm/drop_caches 2>/dev/null || true
echo

for VUS in 1 4 8 12 16 32; do
  ( STAGE=soak MAX_VUS=$VUS SOAK_MIN=30s k6 run --quiet \
      -e STAGE=soak -e MAX_VUS=$VUS -e SOAK_MIN=30s bench/bench.js \
      > /tmp/ram-$VUS.log 2>&1 ) &
  loader=$!
  peak=$BASE; peak_thr=0
  sleep 6
  while kill -0 $loader 2>/dev/null; do
    r=$(rss); t=$(thr)
    [ "$r" -gt "$peak" ] && peak=$r
    [ "$t" -gt "$peak_thr" ] && peak_thr=$t
    sleep 1
  done
  rps=$(grep -oP 'throughput\s+\K[0-9.]+' /tmp/ram-$VUS.log | head -1)
  avg=$(grep '^http (all)' /tmp/ram-$VUS.log | grep -oP 'avg=\K[0-9.]+')
  inflight=$(awk -v r="${rps:-0}" -v a="${avg:-0}" 'BEGIN{printf "%.1f", r*a/1000}')
  delta=$(( peak - BASE ))
  per=$(awk -v d="$delta" -v i="$inflight" 'BEGIN{ if (i>0) printf "%.1f", d/i; else print "0" }')
  printf "%3s VU -> RSS peak %5s MB (delta %+4s MB) | HWM %5s MB | thr %2s | %5s req/s | in-flight %4s | %s MB/in-flight\n" \
    "$VUS" "$peak" "$delta" "$(hwm)" "$peak_thr" "${rps:-?}" "$inflight" "$per"
  echo "$VUS,$BASE,$peak,$delta,$(hwm),$peak_thr,${rps:-0},$inflight,$per" >> "$CSV"
  sleep 3
done

echo
echo "after 10s idle: RSS $(rss) MB, HWM $(hwm) MB, threads $(thr)"
echo
echo "=== csv"; cat "$CSV"
