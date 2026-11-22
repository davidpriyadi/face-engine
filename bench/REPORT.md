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
| RSS idle | **1.148 MB** |
| RSS di bawah beban | **1.153–1.161 MB** (flat, tidak bocor) |
| CPU idle | **0,2 %** dari satu core |
| CPU di bawah beban | **7,8–9,2 core** (77 % dari 12) |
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

## Penggunaan CPU dan RAM

Diukur dari `/proc/<pid>/stat` (delta ticks), bukan `ps %cpu` — `ps` melaporkan
rata-rata sejak proses start, jadi tidak berguna di kondisi idle.

### Idle (service siap, tanpa request)

| Metrik | Nilai |
|---|---|
| CPU | **0,2 %** dari satu core |
| RSS | **1.148 MB** |
| Threads | 62 (sesudah beban turun ke 28) |
| Host RAM terpakai | 1.229 MB dari 32.768 MB |
| Swap | 0 MB |

Komposisi memori (`smaps_rollup`): `Anonymous 1.062 MB` (bobot model + heap arena),
`Private_Clean 90 MB` (kode), `Shared 8 MB`. Tidak ada swap — tidak ada tekanan memori.

### Di bawah beban (8 VU, sustained 25 detik)

| Endpoint | Throughput | CPU | = core | RSS | Threads |
|---|---:|---:|---:|---:|---:|
| detect | 19,4 req/s | 776 % | **7,8** | 1.153 MB | 30 |
| embeddings | 8,9 req/s | 901 % | **9,0** | 1.155 MB | 30 |
| compare | 4,5 req/s | 920 % | **9,2** | 1.161 MB | 32 |

**Puncaknya ~9,2 dari 12 core (77 %).** Tiga core menganggur — itu headroom,
bukan kelaparan CPU: menambah thread tidak menambah throughput (lihat tabel sweep:
3 thread = 9,0 req/s vs 6 thread = 8,8 req/s).

Sebaran per-core saat beban deteksi tidak rata: 3 core >50 % (dua di antaranya
100 %), sisanya 2–37 %. Ini normal untuk ORT dengan `intra_op_num_threads=3` —
thread worker terikat ke core tertentu, jadi kolom "3 core 100 %" dan "total
9 core" mengukur hal berbeda: 9 core itu **akumulasi waktu**, bukan 9 core yang
selalu sibuk.

### RAM tidak bocor (uji 3 siklus)

3 siklus × (60 detik beban + 20 detik idle), total ~4 menit:

| Siklus | Setelah beban | Setelah idle | Throughput |
|---|---:|---:|---:|
| 1 | 1.160 MB | 1.160 MB | 21,3 req/s |
| 2 | 1.160 MB | 1.160 MB | 21,4 req/s |
| 3 | 1.160 MB | 1.160 MB | 21,4 req/s |

RSS **datar sempurna** dan `VmHWM` (puncak) tidak pernah naik lagi setelah siklus
pertama. Angka 1.148 → 1.160 MB yang terlihat di run pertama adalah retensi
allocator (arena glibc/ORT naik sekali lalu dipakai ulang), bukan kebocoran.
Throughput tidak menurun antar siklus — tanda tidak ada fragmentasi yang mengganggu.

### Artinya untuk sizing

- **1 GB per proses worker.** Model 166 MB (ArcFace) + 16 MB (SCRFD), sisanya
  arena kerja ORT. Dengan `--workers 4` siapkan ~4,5 GB.
- **Butuh ~9 core untuk puncak throughput.** Sisa 3 core cukup untuk OS + uvicorn.
- **Tidak butuh RAM besar** — 32 GB jauh berlebih; 4 GB sudah cukup untuk 1 worker.
- Di GPU, RAM CPU turun (bobot model pindah ke VRAM) tapi RSS proses tetap ~600 MB
  karena runtime CUDA memetakan konteks.

Reproduksi: `bash bench/resources.sh` (CPU/RAM idle + per endpoint + per-core),
`bash bench/memdrift.sh` (uji kebocoran 3 siklus).

## Berapa CPU minimum yang layak

Diukur dengan membatasi service lewat systemd `CPUQuota` lalu menyapu
`INTRA_OP_THREADS`. Beban campuran 8 VU, 25 detik per titik, 0% gagal di semua titik.

| CPU budget | Threads | Throughput | p50 | p95 | CPU terpakai | Efisiensi |
|---:|---:|---:|---:|---:|---:|---:|
| 1 core | 1 | 1,1 req/s | 1.378 ms | 5.748 ms | 100% | — |
| 2 core | 2 | 1,9 req/s | 1.729 ms | 7.628 ms | 100% | — |
| 3 core | 2 | 2,8 req/s | 1.282 ms | 4.923 ms | 287%* | — |
| 4 core | 2 | 3,6 req/s | 1.089 ms | 3.801 ms | 376%* | 0,91 req/s/core |
| 6 core | 2 | **5,0 req/s** | 911 ms | 2.585 ms | 536%* | **0,83 req/s/core** |
| 8 core | 3 | 6,3 req/s | 737 ms | 2.018 ms | 678%* | 0,79 req/s/core |
| 12 core | 3 | 7,8 req/s | 609 ms | 1.422 ms | 881%* | 0,65 req/s/core |
| 12 core | 4 | 8,4 req/s | — | — | 991%* | 0,70 req/s/core |

\* angka CPU di atas 100%×core karena `CPUQuota` membatasi **waktu CPU**, dan
proses tetap memakai core sebanyak yang tersedia sesaat sebelum di-throttle —
bukan pelanggaran kuota. Kolom throughput adalah yang mengikat.

### Titik efisiensi terbaik: 4–6 core

- **4 core**: 3,6 req/s, ~0,91 req/s/core — efisiensi tertinggi
- **6 core**: 5,0 req/s, ~0,83 req/s/core — **sweet spot praktis**
- **8 core**: 6,3 req/s — mulai turun ke 0,79
- **12 core**: 7,8 req/s — 0,65, diminishing returns jelas

Dari 6 → 12 core throughput hanya naik **56%** (5,0 → 7,8) padahal core dilipatgandakan
2×. Dari 4 → 6 core naik 39% dengan tambahan 2 core.

### Rekomendasi per kebutuhan

| Kebutuhan | CPU | RAM | p95 yang didapat |
|---|---:|---:|---:|
| Uji coba / dev, < 2 req/s | **2 core** | 2 GB | ~7,6 s (lambat, tapi jalan) |
| Produksi kecil, ~3–4 req/s | **4 core** | 3 GB | ~3,8 s |
| **Produksi rekomendasi, ~5 req/s** | **6 core** | 4 GB | **~2,6 s** |
| Produksi sibuk, ~6–7 req/s | **8 core** | 5 GB | ~2,0 s |
| Throughput maksimum CPU | 12 core | 6 GB | ~1,4 s |

**Jawaban singkat: minimum 4 core, rekomendasi 6 core.**

Di bawah 4 core latency meledak jadi tidak wajar (p95 > 3,8 detik untuk campuran,
`compare` sampai 10 detik di 2 core) — masih berfungsi, tapi tidak layak produksi.
Di atas 8 core uangnya lebih baik dipakai GPU: 12 core hanya memberi 7,8 req/s,
sedangkan satu GPU kelas menengah memberi puluhan req/s untuk model sekecil ini.

Catatan penting: **jangan pasang 12 core lalu berharap 12 req/s.** Bottleneck-nya
bukan jumlah core, tapi `intra_op_threads` — ORT tidak linear. Threads optimal
mengikuti `cores / MAX_CONCURRENCY`, dan di 6 core `threads=2` sama baiknya dengan
`threads=3` (4,99 vs 4,99 req/s), jadi tidak perlu memaksa thread lebih banyak.

Reproduksi: `bash bench/cpu_budget.sh` (menyapu 1–12 core; butuh ~12 menit).

## Berapa request konkuren yang sanggup dilayani

8 core, `INTRA_OP_THREADS=3`, `MAX_CONCURRENCY=8`, beban campuran 25 detik per titik.
"In-flight" = throughput × latency rata-rata (Little's law) — jumlah request yang
benar-benar sedang diproses bersamaan.

| VU | Throughput | p50 | p95 | p99 | Gagal | In-flight |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 3,2 req/s | 297 ms | 848 ms | 894 ms | 0% | 1,3 |
| 4 | 4,9 req/s | 470 ms | 1.095 ms | 1.119 ms | 0% | 2,6 |
| **8** | **6,2 req/s** | **733 ms** | **2.054 ms** | 2.339 ms | **0%** | **5,3** |
| 12 | 6,5 req/s | 1.071 ms | 2.787 ms | 3.192 ms | 0% | 8,1 |
| 16 | 6,8 req/s | 1.343 ms | 3.585 ms | 4.426 ms | 0% | 10,9 |
| 24 | 7,0 req/s | 2.168 ms | 5.139 ms | 6.620 ms | 0% | 16,5 |
| 32 | 7,2 req/s | 2.819 ms | 6.957 ms | 9.002 ms | 0% | 22,1 |

### Jawaban: 8 konkuren aman, 12 masih wajar, di atas itu antrean

- **8 konkuren** → 6,2 req/s, p95 **2,05 detik**. Ini titik seimbang.
- **12 konkuren** → 6,5 req/s, p95 2,79 dtk. Tambah 4 VU hanya dapat +0,3 req/s.
- **16 konkuren** → 6,8 req/s, p95 3,59 dtk. Mulai tidak nyaman.
- **32 konkuren** → 7,2 req/s, p95 **6,96 dtk**. Throughput naik 16% dari 8 VU
  tapi latency naik **3,4×**. Ini antrean, bukan kapasitas.

**Tidak ada satu pun request gagal sampai 32 VU** — service tidak menolak, ia
memperlambat. Itu pilihan desain yang benar untuk API face recognition (lebih baik
menunggu daripada error), tapi artinya **klien harus punya timeout sendiri**,
karena server tidak akan menolak.

### Kenapa throughput mentok ~7 req/s

`MAX_CONCURRENCY=8` adalah limiter internal: di atas 8 request paralel, sisanya
mengantre di semaphore aplikasi — terlihat dari in-flight yang terus naik (5,3 → 22,1)
sementara throughput stagnan (6,2 → 7,2). Bukan CPU yang habis lebih dulu, tapi
slot kerja. **Menaikkan `MAX_CONCURRENCY` tidak akan menolong** di 8 core: sweep
thread sudah menunjukkan ORT jenuh di ~7-8 req/s. Kalau butuh konkuren lebih tinggi
dengan latency tetap, jalannya GPU.

### Untuk konfigurasi klien

| Target | Konkuren klien | Timeout yang disarankan |
|---|---:|---:|
| Latency ketat (p95 < 1 s) | **4** | 10 s |
| Seimbang (p95 ~2 s) | **8** | 15 s |
| Throughput maksimum | 12–16 | 30 s |
| Di atas 16 | jangan | — |

## RAM per tingkat konkuren

Service di-restart bersih dulu supaya baseline jujur, lalu tiap tingkat konkuren
diukur 30 detik. RSS dasar saat idle: **565 MB** (bobot model + arena kosong).

| Konkuren | RSS puncak | Selisih dari idle | Threads | Throughput | In-flight | MB per in-flight |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 596 MB | +31 MB | 24 | 2,0 req/s | 0,6 | 51,7 |
| 4 | 708 MB | +143 MB | 28 | 5,2 req/s | 2,7 | 53,0 |
| **8** | **853 MB** | **+288 MB** | **32** | **8,1 req/s** | **5,5** | **52,4** |
| 12 | 890 MB | +325 MB | 36 | 8,7 req/s | 8,3 | 39,2 |
| 16 | 960 MB | +395 MB | 40 | 9,1 req/s | 11,2 | 35,3 |
| 32 | 1.113 MB | +548 MB | 57 | 9,7 req/s | 22,6 | 24,2 |

### Jawaban: 8 konkuren = **~853 MB**

Rumus yang cocok dengan data: **RAM ≈ 565 MB + ~52 MB × konkuren**, lalu melandai
karena arena ORT dipakai ulang (`in-flight` 22,6 hanya menambah 548 MB, bukan 1.176 MB
kalau benar-benar linear 52 MB/request).

### Yang perlu diwaspadai saat sizing

- **Angka 853 MB itu kondisi baru restart.** Setelah beberapa siklus beban, RSS
  menetap di **~1,16 GB** (retensi allocator, bukan kebocoran — sudah diuji 3 siklus
  datar). Untuk sizing pakai **1,2 GB**, jangan 853 MB.
- **1 GB per worker tetap patokan aman**; 32 GB di mesin uji jauh berlebih.
- Konkuren 32 memakai 1,1 GB — masih di bawah 2 GB, jadi RAM **bukan** kendala
  sebelum CPU. Bottleneck tetap CPU/ORT.
- Threads naik 11 → 57 seiring konkuren. Di atas 32 konkuren, pertumbuhan thread
  lebih cepat daripada throughput — tanda antrean, konsisten dengan temuan
  bahwa batas praktis ~8.

Reproduksi: `bash bench/ram_concurrency.sh` (~4 menit, me-restart service dulu).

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
bash bench/resources.sh            # CPU/RAM idle + per endpoint + per-core
bash bench/memdrift.sh             # uji kebocoran memori 3 siklus
python3 bench/report.py            # tabel dari JSON k6
bash bench/verify_and_report.sh    # kontrak API + tabel
```

Hasil mentah: `bench/results/` (JSON k6 + log CPU/RSS per stage).
