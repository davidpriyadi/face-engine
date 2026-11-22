#!/usr/bin/env python3
"""Print the k6 result tables from the JSON k6 writes per stage."""
import glob
import json
import os
import sys

RESULTS = sys.argv[1] if len(sys.argv) > 1 else "/opt/face-api/bench/results"
rows = []
for path in sorted(glob.glob(os.path.join(RESULTS, "k6-*.json"))):
    stage = os.path.basename(path)[3:-5]
    data = json.load(open(path))
    m = data["metrics"]

    def vals(key):
        return m.get(key, {}).get("values", {})

    req = vals("http_reqs")
    failed = vals("http_req_failed").get("rate", 0) * 100
    checks = vals("checks").get("rate", 0) * 100
    rows.append((stage, req, failed, checks, m))

print(f"{'stage':8s} {'reqs':>6s} {'rps':>7s} {'fail%':>6s} {'chk%':>6s}  "
      f"{'endpoint':11s} {'avg':>8s} {'p50':>8s} {'p95':>8s} {'p99':>8s} {'max':>8s}")
for stage, req, failed, checks, m in rows:
    first = True
    for name, key in (("detect", "detect_ms"),
                      ("embeddings", "embed_ms"),
                      ("compare", "compare_ms"),
                      ("http(all)", "http_req_duration")):
        v = m.get(key, {}).get("values")
        if not v:
            continue
        head = (f"{stage:8s} {int(req.get('count', 0)):6d} {req.get('rate', 0):7.2f} "
                f"{failed:6.2f} {checks:6.2f}  " if first else " " * 41)
        print(f"{head}{name:11s} {v.get('avg', 0):8.1f} {v.get('med', 0):8.1f} "
              f"{v.get('p(95)', 0):8.1f} {v.get('p(99)', 0):8.1f} {v.get('max', 0):8.1f}")
        first = False
    print()

print("integrity:")
for stage, _req, _f, _c, m in rows:
    sim = m.get("compare_similarity", {}).get("values", {})
    liv = m.get("liveness_field_present", {}).get("values", {})
    mm = m.get("compare_similarity_mismatch", {}).get("values", {})
    print(f"  {stage:8s} similarity={sim.get('avg', 0):.6f} "
          f"mismatches={int(mm.get('count', 0))} "
          f"liveness_absent={100 * liv.get('rate', 0):.0f}%")
