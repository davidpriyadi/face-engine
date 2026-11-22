# Runbook: benchmark Face API di GPU

Dokumen ini untuk **kamu** jalankan di mesin GPU. Tujuannya satu: mengubah
"GPU belum pernah diukur" menjadi angka yang bisa dibandingkan langsung dengan
hasil CPU yang sudah ada.

Semua angka CPU di `bench/REPORT.md` berasal dari **Xeon E5-2698B v3 @ 2,0 GHz
(Haswell 2014, AVX2 saja)** di LXC Proxmox 12 core. Itu batas bawah, bukan mesin
normal — jangan bandingkan angka GPU dengan angka itu tanpa memperhitungkan ini.

---

## 0. Yang harus kamu siapkan

| Item | Keterangan |
|---|---|
| Mesin | 1 VM GPU. Rekomendasi termurah: `g4dn.xlarge` (T4 16 GB), **$0,53/jam** |
| OS | Ubuntu 22.04/24.04 (driver NVIDIA dari AWS AMI biasanya sudah ada) |
| Akses | root atau sudo |
| Kode | `git@10.10.10.214:hermes-dev/face-recognition.git` branch `feat/face-api-core` |
| Model | `det_10g.onnx` (16 MB), `w600k_r50.onnx` (166 MB), `addons/liveness.onnx` (1,4 MB) |
| Waktu | ~40 menit total |

**Model tidak ada di repo** (sengaja, file besar). Ambil dari salah satu:
- salin dari mesin lama: `scp -r root@<host>:/opt/models/buffalo_l /opt/models/`
- atau `python -c "from insightface.app import FaceAnalysis; FaceAnalysis(name='buffalo_l')"`

**Jangan jalankan ini di `10.10.10.199`.** Itu host pembanding; kalau diubah,
angka pembandingnya hilang.

---

## 1. Cek GPU terpasang dan dikenali

```bash
nvidia-smi
```

Harus muncul tabel dengan nama GPU, driver version, dan memory. Kalau
`command not found` → driver belum ada, berhenti di sini dan pasang driver dulu.

Catat tiga hal untuk laporan: **nama GPU**, **VRAM**, **driver version**.

```bash
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
```

---

## 2. Install dependency (venv terpisah, jangan ganggu sistem)

```bash
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq python3-venv python3-pip git curl jq bc sysstat unzip

git clone -q git@10.10.10.214:hermes-dev/face-recognition.git /opt/face-api
cd /opt/face-api
git checkout feat/face-api-core

python3 -m venv /opt/faceapi-venv
/opt/faceapi-venv/bin/pip install -q --upgrade pip
```

**Penting — pakai `onnxruntime-gpu`, bukan `onnxruntime`.** Keduanya tidak bisa
hidup bersama; kalau `onnxruntime` sudah terpasang, uninstall dulu.

```bash
/opt/faceapi-venv/bin/pip install -q \
  "numpy>=1.26,<3" "onnxruntime-gpu==1.20.2" \
  opencv-python-headless pillow "scikit-image==0.25.0" \
  "fastapi==0.115.6" uvicorn python-multipart anyio "insightface==0.7.3" \
  httpx==0.28.1
```

> `onnxruntime-gpu==1.20.2` butuh **CUDA 12.x + cuDNN 9**. Kalau mesinmu CUDA 11,
> pakai `onnxruntime-gpu==1.17.1` (CUDA 11.8 + cuDNN 8). Versi lain akan gagal
> saat load library dengan pesan `libcudnn.so.9: cannot open shared object file`.
>
> Catatan: `1.20.1` **tidak ada** di PyPI (hanya 1.20.0 dan 1.20.2). Keduanya
> punya wheel cp312 untuk Python 3.12, jadi tidak perlu turun ke Python 3.10.

---

## 3. Verifikasi CUDA benar-benar terpakai

Ini gerbang paling penting. Kalau langkah ini gagal, semua benchmark setelahnya
mengukur CPU dan angkanya menyesatkan.

```bash
/opt/faceapi-venv/bin/python - <<'PY'
import onnxruntime as ort
print("ort", ort.__version__)
p = ort.get_available_providers()
print("providers:", p)
assert "CUDAExecutionProvider" in p, "GPU TIDAK TERDETEKSI - lihat bagian Troubleshooting"
print("CUDA OK")
PY
```

Output yang benar:

```
ort 1.20.2
providers: ['TensorrtExecutionProvider', 'CUDAExecutionProvider', 'CPUExecutionProvider']
CUDA OK
```

---

## 4. Pasang model

```bash
mkdir -p /opt/models/buffalo_l/addons
# salin det_10g.onnx, w600k_r50.onnx -> /opt/models/buffalo_l/
# salin liveness.onnx              -> /opt/models/buffalo_l/addons/

ls -l /opt/models/buffalo_l /opt/models/buffalo_l/addons
```

Ukuran yang benar:

```
det_10g.onnx      ~16 MB
w600k_r50.onnx   ~166 MB
addons/liveness.onnx ~1,4 MB
```

Samakan checksum dengan mesin lama supaya perbandingan sah:

```bash
sha256sum /opt/models/buffalo_l/*.onnx /opt/models/buffalo_l/addons/*.onnx
```

Di mesin lama: `liveness.onnx` = `87a9ac1d…c4afdb` (1.484.006 byte).

---

## 5. Jalankan service

### 5a. Konfigurasi benchmark (liveness OFF)

Buat unit systemd. Angka yang **berbeda dari versi CPU** saya tandai:

```bash
cat >/etc/systemd/system/face-api.service <<'EOF'
[Unit]
Description=Face API (SCRFD + ArcFace) - GPU benchmark
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory=/opt/face-api
Environment=MODELS_DIR=/opt/models/buffalo_l
Environment=DET_SIZES=96x96,512x512
Environment=EXECUTION_PROVIDER=CUDAExecutionProvider
Environment=MAX_CONCURRENCY=8
Environment=INTRA_OP_THREADS=2
Environment=LIVENESS=off
ExecStart=/opt/faceapi-venv/bin/python -m uvicorn app:app --host 0.0.0.0 --port 9341 --workers 1 --log-level warning
Restart=on-failure
RestartSec=3
KillSignal=SIGINT

[Install]
WantedBy=multi-user.target
EOF

systemctl daemon-reload
systemctl enable --now face-api
sleep 10
systemctl is-active face-api
curl -s http://127.0.0.1:9341/v1/health; echo
```

### 5b. Buktikan session benar-benar di GPU

```bash
curl -s http://127.0.0.1:9341/v1/system | jq '{provider: .model.provider, requested: .model.providers_requested, available: .model.providers_available, sessions: [.sessions[] | .providers]}'
```

**Yang harus kamu lihat:** setiap entri `sessions[].providers` memuat
`"CUDAExecutionProvider"` di urutan pertama. Kalau isinya
`["CPUExecutionProvider"]` saja → service jalan tapi **di CPU**, dan benchmark
akan mengukur CPU. Cek `journalctl -u face-api -n 50`.

> `INTRA_OP_THREADS=2` di GPU: parameter ini hanya memengaruhi op yang jatuh ke
> CPU (pre/post-processing, sebagian reshape). GPU tidak memakainya.

---

## 6. Cek benar dulu, baru ukur

**Jangan benchmark kalau kontraknya belum benar.** Tiga request ini harus lulus
sebelum apa pun yang lain.

```bash
cd /opt/face-api
S=samples/Rob_Lowe_0001.jpg

# 1. detect: harus 1 wajah, ada bbox + 5 landmark + quality
curl -s -X POST http://127.0.0.1:9341/v1/detect -F image=@$S \
  | jq '{faces: (.faces|length), bbox: .faces[0].bbox.pixels, score: .faces[0].detection_score, ms: .processing_ms}'

# 2. embeddings: 512 dimensi, norm 1.0
#    Perhatikan: hasilnya di .faces[].embedding, BUKAN .embeddings[]
#    Perhatikan: hasilnya di .faces[].embedding, BUKAN .embeddings[]
curl -s -X POST http://127.0.0.1:9341/v1/embeddings -F image=@$S \
  | jq '{dim: (.faces[0].embedding|length), norm: ((.faces[0].embedding|map(. * .)|add)|sqrt)}'

# 3. compare: dua foto orang sama -> matched true
curl -s -X POST http://127.0.0.1:9341/v1/compare \
  -F source=@samples/Rob_Lowe_0001.jpg -F target=@samples/Rob_Lowe_0002.jpg \
  | jq '{matched, similarity}'
```

Nilai pembanding dari mesin CPU — bbox dan similarity **harus sama** (embedding
CPU/GPU boleh beda di digit terakhir karena urutan floating point, tapi tidak
boleh beda jauh):

| Field | Nilai CPU | Toleransi GPU |
|---|---|---|
| `bbox.pixels` | `{76,58,99,137}` (bisa beda karena resize) | sama atau ±2 px |
| `.faces[0].embedding` dimensi | 512 | harus 512 |
| `norm` | `1.000000` | 1.000 ± 0,0001 |
| `similarity` | `0.664046` | 0.664 ± 0,002 |
| `matched` | `true` | harus `true` |

Kalau `similarity` beda lebih dari 0,01 → ada masalah numerik, **jangan lanjut**,
laporkan ke saya.

Lalu jalankan suite self-check yang sudah ada:

```bash
/opt/faceapi-venv/bin/python test_engine.py
/opt/faceapi-venv/bin/python test_api.py
```

Keduanya harus cetak `self-check OK`. Di GPU, bagian `CUDA absent -> refused`
akan berbeda karena CUDA-nya ada — itu normal, bukan kegagalan.

---

## 7. Ukur — ini inti dokumennya

Semua skrip ada di `bench/`. Jalankan berurutan; total ~25 menit.
Butuh `k6`:

```bash
curl -sL https://github.com/grafana/k6/releases/download/v0.55.0/k6-v0.55.0-linux-amd64.tar.gz \
  | tar xz -C /tmp
install -m755 /tmp/k6-v0.55.0-linux-amd64/k6 /usr/local/bin/k6
k6 version
```

### Soal kode k6-nya

Tidak perlu tulis skrip baru — `bench/bench.js` sudah ada di repo dan ikut
ter-clone di langkah 2. Isinya:

```
bench/bench.js          skrip k6 utama (5 stage + 3 mode)
bench/endpoint_bench.sh kapasitas per endpoint (7a)
bench/concurrency.sh    batas konkurensi (7b)
bench/final_bench.sh    smoke/load/stress/soak (7c)
bench/resources.sh      CPU/RAM (7c)
bench/latency.sh        latency sekuensial tanpa antrean
```

`bench/bench.js` punya 5 stage dan 3 tombol env:

| Env | Nilai | Arti |
|---|---|---|
| `STAGE` | `smoke` `load` `stress` `soak` `cap` `rate` | pola beban |
| `ONLY` | `detect` `embeddings` `compare` | kunci ke satu endpoint |
| `MAX_VUS` | angka | konkuren maksimum |
| `BASE` | URL | default `http://127.0.0.1:9341` |
| `EXPORT` | `1` | tulis JSON ke `bench/results/` |

Yang diukur, selain latency: `compare_similarity` (uji determinisme model),
`compare_similarity_mismatch` (harus 0), `liveness_field_present`, `detect_faces`.

Contoh menjalankan manual, kalau tidak mau lewat skrip:

```bash
cd /opt/face-api
mkdir -p bench/results                      # k6 tidak bisa membuat direktori

# 8 konkuren, campuran 3 endpoint, 60 detik
STAGE=cap MAX_VUS=8 k6 run -e STAGE=cap -e MAX_VUS=8 bench/bench.js

# embeddings saja
STAGE=cap MAX_VUS=8 ONLY=embeddings k6 run -e STAGE=cap -e MAX_VUS=8 -e ONLY=embeddings bench/bench.js

# kedatangan tetap 5 req/s (lebih mirip trafik nyata)
STAGE=rate RATE=5 DURATION=60s k6 run -e STAGE=rate -e RATE=5 -e DURATION=60s bench/bench.js
```

> `EXPORT=1` hanya perlu kalau mau menyimpan JSON untuk `bench/report.py`. Tanpa
> itu ringkasan tetap tercetak di stdout. Dulu skrip ini selalu menulis JSON ke
> path absolut `/opt/face-api/...`, yang membuat `k6 run` **gagal total** di
> checkout mana pun dengan path berbeda — sudah diperbaiki jadi opt-in relatif.

### 7a. Throughput per endpoint (5 menit)

```bash
bash bench/endpoint_bench.sh 2>&1 | tee /tmp/gpu-endpoint.txt
```

Yang saya butuhkan: baris `detect`, `embeddings`, `compare` beserta `rps` dan `p50/p95`.

**Perbandingan langsung dengan CPU 12 core:**

| Endpoint | CPU (12 core) | GPU harus |
|---|---:|---|
| detect | 22,2 req/s | ? |
| embeddings | 10,2 req/s | ? |
| compare | 5,1 req/s | ? |

### 7b. Konkurensi (6 menit)

```bash
bash bench/concurrency.sh 2>&1 | tee /tmp/gpu-concurrency.txt
```

> **Perhatikan khusus:** ORT CUDA EP menjalankan semua `Run()` pada **satu CUDA
> stream** per session, jadi request paralel bisa **terserialisasi** di GPU. Ini
> hipotesis yang harus dibuktikan, bukan fakta. Kalau throughput mendatar tajam
> sementara latensi naik, itu tanda serialisasi. Solusinya `--workers 2..4`
> (multi-proses) atau beberapa session — saya sarankan **ukur dulu**, jangan
> langsung ubah.

### 7c. Tangga konkurensi penuh dan CPU/RAM (8 menit)

```bash
bash bench/final_bench.sh      2>&1 | tee /tmp/gpu-final.txt
bash bench/resources.sh        2>&1 | tee /tmp/gpu-resources.txt
```

`resources.sh` di GPU memberi tahu berapa RAM host tersisa — bobot model pindah
ke VRAM, jadi RSS CPU seharusnya turun dibanding 1,16 GB di CPU.

### 7d. Beban pada tingkat kedatangan tetap (opsional, 2 menit)

```bash
STAGE=rate RATE=5 DURATION=60s k6 run --quiet bench/bench.js 2>&1 | tee /tmp/gpu-rate.txt
```

Ini mengukur "kalau klien mengirim tepat 5 req/s, berapa latensinya" — lebih
mirip trafik nyata daripada VU.

---

## 8. Yang perlu kamu kirim balik ke saya

Kirim **file-file ini** (atau isinya, tempel saja):

```
/tmp/gpu-endpoint.txt
/tmp/gpu-concurrency.txt
/tmp/gpu-final.txt
/tmp/gpu-resources.txt
```

Plus hasil tiga perintah ini:

```bash
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
curl -s http://127.0.0.1:9341/v1/system | jq '.sessions[].providers'
sha256sum /opt/models/buffalo_l/*.onnx
```

Dan satu hal terakhir, jangan lupa — **harga instance-nya per jam** yang kamu
pakai, karena keputusan akhirnya soal uang, bukan req/s.

---

## 9. Troubleshooting

| Gejala | Penyebab | Perbaikan |
|---|---|---|
| `libcudnn.so.9: cannot open shared object file` | cuDNN 8 terpasang, butuh 9 | `apt install libcudnn9-cuda-12` atau ganti `onnxruntime-gpu==1.17.3` |
| `providers: ['CPUExecutionProvider']` | salah paket ORT | `pip uninstall -y onnxruntime && pip install onnxruntime-gpu==1.20.1` |
| `CUDAExecutionProvider was requested but onnxruntime only has [...]` | service minta CUDA, runtime tidak punya | perbaiki paket ORT, **jangan** ganti ke CPU diam-diam |
| `cudaErrorMemoryAllocation` | VRAM penuh, terlalu banyak session | turunkan `MAX_CONCURRENCY`, restart service |
| Service mati saat start, log kosong | model belum ada / path salah | `journalctl -u face-api -n 50 --no-pager` |
| `similarity` beda >0,01 dari CPU | masalah numerik serius | **berhenti**, kirim log ke saya |
| Throughput GPU < CPU | serialisasi stream, atau GPU terlalu kecil | jalankan 7b, kirim hasilnya |

Baca log: `journalctl -u face-api -n 100 --no-pager`. Log ORT mengandung null
byte, jadi pakai `grep -a` kalau perlu filter.

---

## 10. Kriteria keputusan (pakai ini, jangan perasaan)

Bandingkan dengan cluster CPU termurah yang setara biaya:

| Baseline CPU | Biaya/bln | `g4dn.xlarge` menang kalau |
|---|---:|---|
| 2× `c7i.xlarge` (7,2 req/s) | $261 | **> 10,6 req/s campuran** |
| 4× `c7i.large` (4,8 req/s) | $261 | > 7,1 req/s |

**Aturan:**

- **> 10,6 req/s campuran** → GPU menang secara biaya per request. Pindah.
- **7–10,6 req/s** → seri. Pilih berdasarkan kebutuhan latency `compare`, bukan harga.
- **< 7 req/s** → CPU lebih hemat. Jangan beli GPU.
- **Apa pun hasilnya**, kalau butuh >20 req/s atau SLA latency ketat pada
  `compare` (CPU 2 core pernah 10,5 detik), GPU tetap jawaban — scale-out CPU
  tidak memperbaiki ekor latensi.

Kalau tahan interruption, **spot `g4dn.xlarge` ~$0,11/jam** mengubah matematikanya
total: GPU jadi lebih murah dari CPU on-demand bahkan di 1 req/s. Itu opsi paling
murah kalau arsitekturmu stateless + retry + di belakang LB (kita sudah stateless).

---

## 11. Setelah benchmark: liveness ON (untuk angka akurat produksi)

Benchmark di atas sengaja `LIVENESS=off` supaya sebanding dengan hasil CPU. Untuk
angka produksi, ulangi **hanya bagian 7a** dengan liveness aktif:

```bash
sed -i 's/^Environment=LIVENESS=off/Environment=LIVENESS=on/' /etc/systemd/system/face-api.service
systemctl daemon-reload && systemctl restart face-api
sleep 10
bash bench/endpoint_bench.sh 2>&1 | tee /tmp/gpu-endpoint-liveness.txt
```

Model liveness hanya 80×80 — biaya GPU-nya kecil, tapi perpindahan memori
host→device per wajah bisa lebih mahal dari komputasinya. Itu sebabnya diukur
terpisah, bukan diasumsikan.

---

## Jawaban singkat untuk "ngapain ini semua"

Karena satu jam GPU = **$0,53**, dan keputusan yang dipertaruhkan ratusan dolar
per bulan. Tanpa pengukuran ini, memilih GPU cuma tebak-tebakan; dengan pengukuran
ini, pilihannya punya angka.

Kirim dokumen/hasilnya ke saya, dan saya buatkan tabel pembanding + rekomendasi
final berbasis data, bukan perkiraan.
