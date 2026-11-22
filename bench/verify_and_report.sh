#!/usr/bin/env bash
# End-to-end verification on the benchmark host, then a report skeleton with the
# numbers this run actually produced. No fabricated figures: every field is read
# back from k6 JSON output.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
OUT="$PWD/bench/results"

echo "=== verification: same contract as the dev box"
python3 - <<'PY'
import json, urllib.request, subprocess, sys
B = "http://127.0.0.1:9341"
def get(p):
    return json.load(urllib.request.urlopen(B + p, timeout=10))
def post(p, files, expect):
    args = ["curl", "-s", "-w", "\n%{http_code}", "-X", "POST", B + p]
    for k, v in files.items():
        # Only image fields are uploads; form scalars must not get the @ prefix.
        args += ["-F", f"{k}=@{v}" if k in ("image", "source", "target") else f"{k}={v}"]
    out = subprocess.run(args, capture_output=True, text=True).stdout
    body, _, code = out.rpartition("\n")
    print(f"  {p:16s} {code} (want {expect}) {'OK' if int(code) == expect else 'FAIL'}")
    assert int(code) == expect, f"{p} returned {code}, wanted {expect}: {body[:200]}"
    return json.loads(body) if body.startswith("{") else {}

S = "samples/"
h = get("/v1/health"); print("  health         ", h["status"], "v", h["version"])
sysd = get("/v1/system")
print("  liveness       ", sysd["model"]["liveness"])
print("  threads/conc   ", sysd["model"]["intra_op_threads"], "/", sysd["model"]["concurrency"]["max_concurrency"])

d = post("/v1/detect", {"image": S + "Rob_Lowe_0001.jpg"}, 200)
f = d["faces"][0]
# The liveness field must match the deployment, not a hardcoded expectation:
# benchmark hosts run LIVENESS=off, correctness runs have it on.
live_on = sysd["model"]["liveness"]["enabled"]
if live_on:
    assert "liveness" in f, "liveness is enabled but the field is missing"
else:
    assert "liveness" not in f, "liveness must be absent when disabled"
assert len(f["landmarks"]) == 5
print("  detect bbox    ", f["bbox"]["pixels"], "score", f["detection_score"])

e = post("/v1/embeddings", {"image": S + "Rob_Lowe_0001.jpg"}, 200)
emb = e["faces"][0]["embedding"]
norm = sum(v * v for v in emb) ** 0.5
print(f"  embedding      dim={len(emb)} L2norm={norm:.6f}")
assert len(emb) == 512 and abs(norm - 1.0) < 1e-5

c = post("/v1/compare", {"source": S + "Rob_Lowe_0001.jpg", "target": S + "Rob_Lowe_0002.jpg"}, 200)
print("  compare        sim", c["similarity"], "matched", c["matched"])
assert c["matched"] is True

c2 = post("/v1/compare", {"source": S + "Rob_Lowe_0001.jpg", "target": S + "Rob_Lowe_0002.jpg"}, 200)
assert abs(c2["similarity"] - c["similarity"]) < 1e-9, "similarity not deterministic"
print("  determinism    identical on repeat")

# Build a GIF without PIL: a 1x1 GIF is a fixed 35-byte header.
open("/tmp/t.gif", "wb").write(
    b"GIF89a\x01\x00\x01\x00\x80\x00\x00\x00\x00\x00\xff\xff\xff!"
    b"\xff\x0bNETSCAPE2.0\x03\x01\x00\x00\x00!\xf9\x04\x01\x00\x00\x00\x00,"
    b"\x00\x00\x00\x00\x01\x00\x01\x00\x00\x02\x02D\x01\x00;"
)
bad = post("/v1/detect", {"image": "/tmp/t.gif"}, 422)
assert bad["error"]["code"] == "invalid_image", bad
bad = post("/v1/detect", {"image": S + "Rob_Lowe_0001.jpg", "max_faces": "0"}, 400)
assert bad["error"]["code"] == "invalid_request", bad
print("ALL CONTRACT CHECKS PASSED")
PY

echo
echo "=== extracting metrics from k6 JSON"
python3 - <<'PY'
import json, glob, os
for path in sorted(glob.glob("bench/results/k6-*.json")):
    stage = os.path.basename(path)[3:-5]
    d = json.load(open(path))
    m = d["metrics"]
    def v(key, stat):
        return m.get(key, {}).get("values", {}).get(stat)
    req = m["http_reqs"]["values"]
    print(f"\n[{stage}]")
    print(f"  requests={int(req['count'])} rps={req['rate']:.2f} "
          f"failed={100*m['http_req_failed']['values']['rate']:.2f}% "
          f"checks={100*m['checks']['values']['rate']:.2f}%")
    for name, key in (("detect","detect_ms"),("embeddings","embed_ms"),("compare","compare_ms")):
        if key in m:
            x = m[key]["values"]
            print(f"  {name:11s} n={int(x['count']):5d} avg={x['avg']:7.1f} "
                  f"p50={x['med']:7.1f} p95={x['p(95)']:8.1f} p99={x['p(99)']:8.1f} max={x['max']:8.1f}")
    vu = m.get("vus_max", {}).get("values", {}).get("max")
    print(f"  peak VUs={vu}")
PY
