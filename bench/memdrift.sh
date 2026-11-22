#!/usr/bin/env bash
# Memory drift check: does RSS return to baseline after load stops?
# A real leak keeps climbing across cycles; allocator retention plateaus.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
PID=$(systemctl show -p MainPID --value face-api)
rss() { awk '/VmRSS/{printf "%d", $2/1024}' /proc/$PID/status; }
hwm() { awk '/VmHWM/{printf "%d", $2/1024}' /proc/$PID/status; }

echo "=== baseline idle"
echo "  RSS $(rss) MB | HWM $(hwm) MB"
/mnt/none 2>/dev/null || true
echo "  smaps_rollup:"
awk '/^(Rss|Pss|Anonymous|Shared_Clean|Shared_Dirty|Private_Clean|Private_Dirty|Swap):/{printf "    %-16s %6.1f MB\n", $1, $2/1024}' /proc/$PID/smaps_rollup

for cycle in 1 2 3; do
  echo
  echo "=== cycle $cycle: 60s detect load, then 20s idle"
  ONLY=detect STAGE=soak MAX_VUS=8 SOAK_MIN=60s k6 run --quiet \
    -e STAGE=soak -e MAX_VUS=8 -e SOAK_MIN=60s -e ONLY=detect bench/bench.js \
    > /tmp/drift-$cycle.log 2>&1
  echo "  after load : RSS $(rss) MB | HWM $(hwm) MB"
  sleep 20
  echo "  after idle : RSS $(rss) MB | HWM $(hwm) MB"
  grep -oP 'throughput\s+\K[0-9.]+' /tmp/drift-$cycle.log | head -1 | xargs -I{} echo "  throughput : {} req/s"
done

echo
echo "=== verdict"
echo "  final RSS $(rss) MB, HWM $(hwm) MB"
echo "  If RSS is flat across cycles after idle, growth was allocator retention."
