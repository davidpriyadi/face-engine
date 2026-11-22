#!/usr/bin/env bash
# Per-endpoint latency without gawk-only functions (mawk has no asort).
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
B=http://127.0.0.1:9341

stat() {  # stat <label> <file-of-seconds>
  sort -n "$2" | awk -v e="$1" '
    {a[NR]=$1; s+=$1}
    END {
      printf "  %-11s n=%3d avg=%.1fms p50=%.1fms p95=%.1fms max=%.1fms\n",
        e, NR, s/NR*1000, a[int(NR*0.5)]*1000, a[int(NR*0.95)]*1000, a[NR]*1000
    }'
}

T=$(mktemp -d)
for _ in $(seq 30); do
  curl -s -o /dev/null -w "%{time_total}\n" -X POST "$B/v1/detect" \
    -F "image=@samples/Rob_Lowe_0001.jpg" >> "$T/detect"
done
for _ in $(seq 30); do
  curl -s -o /dev/null -w "%{time_total}\n" -X POST "$B/v1/embeddings" \
    -F "image=@samples/Rob_Lowe_0001.jpg" >> "$T/emb"
done
for _ in $(seq 30); do
  curl -s -o /dev/null -w "%{time_total}\n" -X POST "$B/v1/compare" \
    -F "source=@samples/Rob_Lowe_0001.jpg" -F "target=@samples/Rob_Lowe_0002.jpg" >> "$T/cmp"
done

echo "=== single-request latency, sequential (30 samples)"
stat detect "$T/detect"
stat embeddings "$T/emb"
stat compare "$T/cmp"
rm -rf "$T"
