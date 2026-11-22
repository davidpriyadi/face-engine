# Face API — Benchmark Report

Mesin: `10.10.10.199` (hostname `training`), Debian 13, 12 vCPU, 32 GB RAM,
**tanpa GPU**, CPU Execution Provider. Model buffalo_l (SCRFD `det_10g` +
ArcFace `w600k_r50`). Liveness **OFF** sesuai permintaan (benchmark detect/recognize).

- Tanggal: 22 Nov 2026
- Versi service: `1.1.0`
- Tool: **k6 v0.55.0** (dipilih dari k6 / ab / wrk — k6 bisa multipart upload,
  menulis JSON terstruktur, dan punya threshold otomatis)
- Endpoint diuji: `/v1/detect`, `/v1/embeddings`, `/v1/compare`

## Ringkasan

| Metrik | Nilai |
|---|---|
| Throughput campuran 3 endpoint | **9,3 req/s** |
| Throughput `/v1/detect` saja | **22,2 req/s** |
| Throughput `/v1/embeddings` saja | **10,2 req/s** |
| Throughput `/v1/compare` saja | **5,1 req/s** |
| Latency detect (idle) | **110 ms** p50 |
| Latency embeddings (idle) | **260 ms** p50 |
| Latency compare (idle) | **518 ms** p50 |
| Error rate (semua stage) | **0,00 %** |
| Check pass rate | **100 %** |
| Peak RSS | **1.076 MB** |
| Peak CPU | **97,7 %** dari 12 core |
| Kebocoran memori | tidak terlihat (soak 3 menit, RSS datar) |

## Konfigurasi akhir

```
MAX_CONCURRENCY=8
INTRA_OP_THREADS=3
OMP_NUM_THREADS=3
LIVENESS=off
EXECUTION_PROVIDER=CPUExecutionProvider
```

Angka ini **bukan tebakan** — hasil sweep 9 kombinasi:

| threads | concurrency | rps | p95 (semua) |
|---:|---:|---:|---:|
| auto | 4 | 4,92 | 1.391 ms |
| 2 | 4 | 5,23 | 1.251 ms |
| 3 | 4 | 5,85 | 1.104 ms |
| 4 | 4 | 6,75 | 1.015 ms |
| 6 | 4 | 6,97 | 988 ms |
| **3** | **8** | **9,02** | 1.509 ms |
| 6 | 8 | 8,78 | 1.635 ms |
| 3 | 2 | 3,67 | 841 ms |
| 6 | 2 | 5,62 | 572 ms |

## Hasil per stage

| Stage | Request | rps | Gagal | Check |
|---|---:|---:|---:|---:|
| smoke (1 VU) | 66 | 3,30 | 0,00 % | 100 % |
| load (8 VU) | 711 | 6,76 | 0,00 % | 100 % |
| stress (8→32 VU) | 1.076 | 9,34 | 0,00 % | 100 % |
| soak (4 VU, 3 mnt) | 1.531 | 9,27 | 0,00 % | 100 % |

Latency (ms):

| Stage | Endpoint | avg | p50 | p95 | p99 | max |
|---|---|---:|---:|---:|---:|---:|
| smoke | detect | 111 | 108 | 124 | 129 | 131 |
| smoke | embeddings | 265 | 260 | 291 | 314 | 320 |
| smoke | compare | 533 | 518 | 597 | 623 | 630 |
| load | detect | 218 | 227 | 297 | 343 | 360 |
| load | embeddings | 532 | 539 | 719 | 797 | 870 |
| load | compare | 1.132 | 1.151 | 1.459 | 1.653 | 1.722 |
| stress | detect | 967 | 776 | 2.089 | 2.585 | 5.931 |
| stress | embeddings | 1.373 | 1.200 | 2.551 | 3.582 | 4.157 |
| stress | compare | 2.577 | 2.332 | 4.891 | 6.040 | 7.322 |
| soak | detect | 269 | 270 | 363 | 411 | 466 |
| soak | embeddings | 646 | 652 | 842 | 885 | 928 |
| soak | compare | 1.312 | 1.307 | 1.634 | 1.761 | 1.829 |

## Verifikasi integritas selama beban

Dijalankan di dalam setiap stage, bukan hanya di akhir:

- `compare_similarity` = **0,663907** identik di semua 3.384 request compare
- `similarity_mismatch` = **0** → model deterministik di bawah beban
- `liveness_field_present` = **100 %** → field `liveness` benar-benar absen saat dimatikan
- Embedding selalu 512-dim, L2 norm 1,000000
- 0 respons 5xx

## Scaling: temuan utama

**Baseline 16 VU hanya 5,33 req/s** padahal mesin 12 core. Penyebabnya bukan CPU,
tapi **thread oversubscription**: onnxruntime default memakai semua 12 thread per
session, jadi 4 request paralel = 48 thread rebutan 12 core.

`OMP_NUM_THREADS` **tidak berpengaruh** ke onnxruntime — harus lewat
`SessionOptions.intra_op_num_threads`. Setelah itu:

```
auto  (12 thread/sesi, 4 paralel)  -> 4,92 req/s, 77 thread OS
3 thread/sesi, 8 paralel           -> 9,02 req/s, 11 thread OS
```

Throughput naik **+83 %** dengan **thread lebih sedikit**. Pelajaran: untuk
CPU inference dengan banyak request paralel, batasi thread per session dan biarkan
paralelisme datang dari antrean request.

Deteksi saja (tanpa ArcFace) mencapai **21–23 req/s** — jadi biaya recognition
(ArcFace 112×112 + 512-dim) adalah bottleneck utama, sekitar 60 % waktu request.

## Kapasitas per endpoint (diukur terpisah)

Campuran 3 endpoint memberi **~9 req/s**, tapi itu rata-rata yang menyembunyikan
perbedaan besar. Diukur satu per satu (`ONLY=<endpoint>`, 8 VU, hold 45 detik):

| Endpoint | Throughput | p50 | p95 | p99 | Yang dikerjakan per request |
|---|---:|---:|---:|---:|---|
| `/v1/detect` | **22,2 req/s** | 298 ms | 400 ms | 446 ms | SCRFD 2 skala + NMS + quality |
| `/v1/embeddings` | **10,2 req/s** | 658 ms | 857 ms | 932 ms | detect + align 112px + ArcFace |
| `/v1/compare` | **5,1 req/s** | 1.321 ms | 1.643 ms | 1.738 ms | 2× (detect + align + ArcFace) |

Latency single-request berurutan (tanpa antrean, 30 sampel):

| Endpoint | avg | p50 | p95 | max |
|---|---:|---:|---:|---:|
| detect | 110 ms | 108 ms | 118 ms | 121 ms |
| embeddings | 260 ms | 254 ms | 277 ms | 304 ms |
| compare | 529 ms | 519 ms | 572 ms | 622 ms |

### Apa arti angka embeddings

Satu request `/v1/embeddings` = deteksi **+** ArcFace. Selisih latency
`260 − 110 = 150 ms` adalah biaya ArcFace saja: align `norm_crop(112)` +
inferensi `w600k_r50` + L2 normalize. Jadi **58 % waktu embeddings adalah recognition**.

Kapasitas naik dari 3,8 req/s (teoretis 1 thread: 1000/260) ke **10,2 req/s** dengan
3 thread — efisiensi paralel 2,7×, bukan 3×, karena ada serialisasi di decode gambar,
GIL, dan memori bersama.

Perhatikan latency naik 2,5× (254 → 658 ms p50) untuk mendapat throughput 2,7×.
Untuk pemakaian interaktif (KYC, absensi) latency ini masih wajar. Untuk batch
besar, 8 VU/10 rps berarti 1 juta wajah butuh ~27 jam di satu instance CPU ini.
Di GPU, tahap recognition inilah yang turun paling drastis.

### Perbandingan dengan campuran

| Beban | Throughput | Rata-rata p50 |
|---|---:|---:|
| Campuran 1:1:1 | 9,3 req/s | 529 ms |
| detect saja | 22,2 req/s | 298 ms |
| embeddings saja | 10,2 req/s | 658 ms |
| compare saja | 5,1 req/s | 1.321 ms |

Campuran 9,3 req/s lebih rendah dari embeddings-saja 10,2 req/s karena 1/3
request adalah `compare` yang memakan dua slot kerja. Kalau pemakaian nyata kamu
mayoritas enroll (embeddings saja), patokan yang benar **10,2 req/s**, bukan 9,3.

## Batas yang diketahui

- **Tanpa GPU.** Semua angka CPU. Dengan CUDA, deteksi biasanya 5–10× lebih cepat,
  tapi belum diukur di mesin ini (tidak ada GPU).
- **1 worker uvicorn.** Belum diuji `--workers > 1`; dengan model 175MB per proses,
  RAM jadi batas (1 GB per worker).
- **Gambar uji kecil** (250×250). Foto 12 MP akan jauh lebih lambat di tahap decode
  dan deteksi 512×512.
- **Soak hanya 3 menit.** Cukup untuk melihat kebocoran kasar, bukan untuk validasi
  berhari-hari.
- **Belum diuji**: request timeout di bawah beban, klien yang memutus koneksi di tengah
  inferensi, dan `/v1/detect` dengan 100 wajah sekaligus.

## Cara reproduksi

Di mesin target:

```bash
bash deploy/install_deps.sh        # venv + wheel (CPU; ganti ke onnxruntime-gpu untuk GPU)
bash deploy/install_service.sh     # unit systemd, liveness off
bash bench/sweep.sh                # cari titik optimal thread/concurrency
bash bench/final_bench.sh          # smoke + load + stress + soak
bash bench/latency.sh              # latency single-request
bash bench/endpoint_bench.sh       # kapasitas per endpoint (ONLY=...), terpisah
python3 bench/report.py            # tabel dari JSON k6
bash bench/verify_and_report.sh    # kontrak API + tabel
```

Hasil mentah: `bench/results/` (JSON k6 + log CPU/RSS per stage).
