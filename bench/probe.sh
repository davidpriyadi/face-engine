#!/usr/bin/env bash
# Per-endpoint capacity probe, run on the target host.
set -uo pipefail
cd /opt/face-api || exit 1
B=http://127.0.0.1:9341

echo "=== single-request latency (10 samples each)"
for ep in detect embeddings; do
  for _ in $(seq 10); do
    curl -s -o /dev/null -w "%{time_total}\n" -X POST "$B/v1/$ep" \
      -F "image=@samples/Rob_Lowe_0001.jpg"
  done | awk -v e="$ep" '{a[NR]=$1; s+=$1} END{asort(a); printf "  %-11s n=%d avg=%.3fs p50=%.3fs p95=%.3fs\n", e, NR, s/NR, a[int(NR*0.5)], a[int(NR*0.95)+ (NR>19?0:0)]}'
done
for _ in $(seq 10); do
  curl -s -o /dev/null -w "%{time_total}\n" -X POST "$B/v1/compare" \
    -F "source=@samples/Rob_Lowe_0001.jpg" -F "target=@samples/Rob_Lowe_0002.jpg"
done | awk '{a[NR]=$1; s+=$1} END{asort(a); printf "  %-11s n=%d avg=%.3fs p50=%.3fs p95=%.3fs\n", "compare", NR, s/NR, a[int(NR*0.5)], a[int(NR*0.95)]}'

echo
echo "=== wall time for N concurrent detects (parallel curl, 1 face each)"
for n in 1 4 8 16 32; do
  start=$(date +%s.%N)
  for _ in $(seq "$n"); do
    curl -s -o /dev/null -X POST "$B/v1/detect" -F "image=@samples/Rob_Lowe_0001.jpg" &
  done
  wait
  end=$(date +%s.%N)
  awk -v n="$n" -v s="$start" -v e="$end" \
    'BEGIN{d=e-s; printf "  %2d parallel -> %6.2fs wall, %6.2f req/s\n", n, d, n/d}'
done

echo
echo "=== sustained: 8 VUs, 15s hold (cap stage)"
k6 run --quiet -e STAGE=cap -e MAX_VUS=8 bench/bench.js 2>&1 \
  | grep -E 'throughput|failed|checks passed|detect |embeddings |compare '
