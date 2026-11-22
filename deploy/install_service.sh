#!/usr/bin/env bash
# Install the benchmark instance of Face API on a target host.
# Liveness stays OFF: this instance measures detection + recognition throughput.
set -euo pipefail
UNIT=/etc/systemd/system/face-api.service
install -m 0644 /opt/face-api/deploy/face-api-bench.service "$UNIT"
systemctl daemon-reload
systemctl enable face-api >/dev/null 2>&1 || true
systemctl restart face-api
for _ in $(seq 1 40); do
  if curl -fsS -m 2 http://127.0.0.1:9341/v1/health >/dev/null 2>&1; then
    echo "READY"
    curl -s http://127.0.0.1:9341/v1/health
    echo
    exit 0
  fi
  sleep 2
done
echo "NOT READY"
journalctl -u face-api -n 30 --no-pager
exit 1
