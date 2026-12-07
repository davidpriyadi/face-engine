# Face API

Self-hosted face detection / comparison / embeddings. Port dari
[insightface server](https://github.com/deepinsight/insightface/tree/master/server/backend/insightface_server),
dipotong jadi lima route inti. Tanpa UI, tanpa database, tanpa collections/monitors.

Model: SCRFD `det_10g.onnx` + ArcFace `w600k_r50.onnx` (buffalo_l), 512-dim embedding.
Backend dlib juga tersedia; API/service-nya sama, lihat [DLIB.md](DLIB.md).

## Struktur

API dan service logic dipakai bersama di `core/`; backend hanya mengimplementasikan
kontrak inference (`core/contracts.py`):

```
app.py                     entry point; FACE_BACKEND=insightface|dlib|multi
app_multi.py               entry point satu port, dua prefix
core/
  contracts.py             protocol Backend + Settings
  app.py                   factory: lifespan, middleware, exception handler, router
  types.py                 dataclass Face (backend-neutral)
  errors.py                ServiceError/ApiError (bawa code+status)
  concurrency.py           Limiter (bounding)
  quality.py               sharpness/brightness/pose
  api/
    auth.py                Bearer key opsional, constant-time
    envelope.py            response + request_id
    routes.py              5 route HTTP (dipakai semua backend)
  services/
    images.py              decode upload (batas byte/pixel, EXIF)
    presentation.py        wire format wajah
    selection.py           pilih wajah atau error
engines/
  insightface/             backend SCRFD + ArcFace
    app.py                 factory backend
    config.py              Settings + validasi env
    inference/
      base.py              provider selection, parse_sizes, l2, cosine
      detector.py          SCRFD multi-size + NMS global
      recognizer.py        ArcFace + norm_crop
      engine.py            orkestrasi detect -> embed + similarity
  dlib/                    backend dlib
    app.py                 factory backend
    config.py              DlibSettings + env DLIB_*
    inference/
      base.py              distance similarity
      types.py             state 68 landmark khusus dlib
      detector.py          HOG/CNN + 68-point landmarks
      recognizer.py        dlib ResNet 128-dim
      engine.py            orkestrasi detect -> embed + similarity
```

## Setup

```bash
python -m venv .venv && . .venv/bin/activate

# Linux GPU (CUDA 12 + cuDNN 9): installs onnxruntime-gpu and builds dlib with CUDA
DLIB_USE_CUDA=1 pip install -r requirements.txt

# macOS / CPU-only
pip install -r requirements.txt
```

`dlib` dibuild dari source official, jadi butuh **CMake + compiler C++**:

```bash
# Debian/Ubuntu
sudo apt-get install -y build-essential cmake libopenblas-dev liblapack-dev libx11-dev
# macOS
brew install cmake
```

Model buffalo_l (~330MB, tidak di-commit) diunduh sekali:

```bash
python -c "from insightface.app import FaceAnalysis; FaceAnalysis(name='buffalo_l', root='~/.insightface')"
```

Atau taruh manual: `det_10g.onnx` + `w600k_r50.onnx` di satu direktori, lalu set `MODELS_DIR`.

## Jalan

```bash
# FACE_BACKEND=insightface (default), dlib, atau multi
# Tanpa EXECUTION_PROVIDER, CUDA dipakai otomatis kalau tersedia.
python -m uvicorn app:app --host 0.0.0.0 --port 9341
```

Swagger: `http://<ip-vm>:9341/docs`

### Satu port, dua backend

`FACE_BACKEND=multi` menjalankan InsightFace dan dlib dalam **satu proses** dan
**satu port**, dengan path terpisah:

```text
http://host:9341/insightface/v1/detect
http://host:9341/dlib/v1/detect
```

Environment yang sama sudah mencakup kedua backend (`requirements.txt`):

```bash
FACE_BACKEND=multi \
  MODELS_DIR="$HOME/.insightface/models/buffalo_l" \
  DLIB_MODELS_DIR="$HOME/.dlib-face/models" \
  EXECUTION_PROVIDER=CUDAExecutionProvider \
  DLIB_DETECTOR=cnn \
  python -m uvicorn app:app --host 0.0.0.0 --port 9341
```

`DLIB_DETECTOR=cnn` membuat deteksi dlib ikut GPU; `hog` tetap CPU.

Test mode gabungan:

```bash
MODELS_DIR="$HOME/.insightface/models/buffalo_l" \
DLIB_MODELS_DIR="$HOME/.dlib-face/models" \
.venv/bin/python test_multi_api.py
```

Docker default sekarang GPU (mode multi); CPU hanya lewat build-arg (lihat bagian
Docker di bawah).

Sebagai service permanen (biar hidup lagi tiap reboot):

```bash
cp face-api.service /etc/systemd/system/
systemctl daemon-reload && systemctl enable --now face-api
```

Edit `WorkingDirectory`/`ExecStart` di unit kalau path repo bukan `/root/face-api`.

Untuk backend **dlib** yang terpisah (paket, config, port, dan Dockerfile sendiri),
lihat [DLIB.md](DLIB.md).

## Docker

Satu `Dockerfile` untuk service gabungan. Gambar default menjalankan kedua backend
di satu port:

```text
/insightface/v1/*
/dlib/v1/*
```

Model buffalo_l dan model dlib diunduh saat **build** dan ikut ke dalam image.
Build pertama lebih lama karena `dlib==20.0.1` official dikompilasi dari source
(CMake + compiler), bukan memakai wheel pihak ketiga.

### GPU (default)

Butuh NVIDIA Container Toolkit, CUDA 12, dan cuDNN 9:

```bash
docker build -t face-api:gpu .
docker run --rm --gpus all -p 9341:9341 face-api:gpu
```

Image default menjalankan kedua backend di GPU (`EXECUTION_PROVIDER=CUDAExecutionProvider`,
`DLIB_DETECTOR=cnn`). `CUDAARCHS` default `75;80;86;89`; override kalau target
H100 (`--build-arg CUDAARCHS=90`) atau GPU lain.

Swagger: `http://127.0.0.1:9341/docs`

Aggregate health (tanpa auth): `http://127.0.0.1:9341/health`

### CPU

```bash
docker build \
  --build-arg BASE_IMAGE=python:3.10-slim-bookworm \
  --build-arg BUILDER_BASE_IMAGE=python:3.10-slim-bookworm \
  --build-arg ONNXRUNTIME_PACKAGE=onnxruntime==1.20.1 \
  --build-arg DLIB_USE_CUDA=OFF \
  -t face-api:cpu .

docker run --rm -p 9341:9341 \
  -e EXECUTION_PROVIDER=CPUExecutionProvider \
  -e DLIB_DETECTOR=hog \
  face-api:cpu
```

Catatan: `onnxruntime-gpu` hanya tersedia untuk **linux/amd64**. Di Apple Silicon,
build CPU lebih sederhana; build GPU memerlukan `--platform linux/amd64` dan
emulasi, dan tidak bisa mengakses GPU Mac (tidak ada NVIDIA CUDA).

`DLIB_USE_CUDA=ON` membuat dlib dikompilasi dengan CUDA (butuh builder CUDA
**devel**). Operasi dlib yang tidak punya implementasi CUDA tetap berjalan di CPU.
`CUDAARCHS` harus sesuai GPU target: T4 `75`, A100 `80`, A10/L4 `86`/`89`,
H100 `90`.

### Override / mount model

```bash
# ganti URL download saat build
docker build \
  --build-arg BUFFALO_URL=https://mirror-contoh/buffalo_l.zip \
  --build-arg SHAPE_PREDICTOR_URL=https://mirror/shape.dat.bz2 \
  -t face-api:gpu .

# atau pakai model dari host
docker run --rm --gpus all -p 9341:9341 \
  -v "$HOME/.insightface/models/buffalo_l:/models/buffalo_l:ro" \
  -v "$HOME/.dlib-face/models:/models/dlib:ro" \
  face-api:gpu
```

Env runtime: `API_KEY`, `MAX_CONCURRENCY`, `INTRA_OP_THREADS`, `DET_SIZES`,
`EXECUTION_PROVIDER`, `FACE_BACKEND`, `DLIB_*`. Contoh:

```bash
docker run --rm --gpus all -p 9341:9341 \
  -e API_KEY=rahasia \
  -e MAX_CONCURRENCY=8 \
  -e INTRA_OP_THREADS=2 \
  -e DLIB_DETECTOR=cnn \
  face-api:gpu
```

Single-backend mode tetap bisa dari image yang sama:

```bash
# insightface saja, path /v1/*
docker run --rm --gpus all -p 9341:9341 -e FACE_BACKEND=insightface face-api:gpu

# dlib saja, path /v1/* (port host 9342)
docker run --rm --gpus all -p 9342:9341 -e FACE_BACKEND=dlib face-api:gpu
```

## Endpoint

| Method | Path | Body | Fungsi |
|---|---|---|---|
| GET | `/v1/health` | – | readiness, tanpa auth |
| GET | `/v1/system` | – | info model + config aktif |
| POST | `/v1/detect` | `image`, `max_faces?` | deteksi saja, tanpa embedding |
| POST | `/v1/embeddings` | `image` | 1 wajah terpilih + embedding (512-dim InsightFace / 128-dim dlib) |
| POST | `/v1/compare` | `source`, `target`, `threshold?` | similarity sesuai backend + `matched` |

`image`/`source`/`target` = multipart file (JPEG/PNG/WebP/BMP).

Di mode multi (default Docker), prefix semua path dengan `/insightface` atau
`/dlib`, misalnya `/insightface/v1/detect` atau `/dlib/v1/compare`.

## Contoh

```bash
B=http://127.0.0.1:9341
curl -s -X POST $B/v1/detect     -F "image=@face.jpg" -F "max_faces=5"
curl -s -X POST $B/v1/embeddings -F "image=@face.jpg"
curl -s -X POST $B/v1/compare    -F "source=@a.jpg" -F "target=@b.jpg" -F "threshold=0.4"
```

```json
{"faces":[{"bbox":{"pixels":{"x":76,"y":58,"width":99,"height":137},
  "normalized":{"left":0.304,"top":0.232,"width":0.396,"height":0.548}},
  "landmarks":[[108.21,112.489], ...],
  "detection_score":0.895684,
  "quality":{"score":0.83,"sharpness":0.86,"brightness":0.54,"pose":0.88}}],
 "image":{"width":250,"height":250,"sha256":"..."},
 "processing_ms":92.1,
 "request_id":"..."}
```

`/v1/embeddings` mengembalikan `faces[0].embedding` (512 float) + `model`.
`/v1/compare` mengembalikan `matched`, `similarity`, `threshold`, `source_face`, `target_face`.

## Error

Semua error pakai envelope sama, termasuk `request_id`:

```json
{"error":{"code":"face_not_found","message":"No usable face was detected.","details":{}},
 "request_id":"..."}
```

| HTTP | code | kapan |
|---|---|---|
| 400 | `invalid_request` | field wajib hilang / nilai di luar range |
| 401 | `unauthorized` | `API_KEY` diset, Bearer salah/hilang |
| 404 | `route_not_found` | path salah |
| 413 | `image_too_large` | byte > `MAX_IMAGE_BYTES` atau pixel > `MAX_IMAGE_PIXELS` |
| 422 | `invalid_image` | bukan JPEG/PNG/WebP/BMP atau gagal decode |
| 422 | `face_not_found` | tidak ada wajah terdeteksi (embeddings/compare) |
| 503 | `request_timeout` | lewat `REQUEST_TIMEOUT_SECONDS` |
| 500 | `internal_error` | bug tak terduga |

## Konfigurasi (env)

| Env | Default |
|---|---|
| `MODELS_DIR` | `/root/.insightface/models/buffalo_l` |
| `DET_FILE` / `REC_FILE` | `det_10g.onnx` / `w600k_r50.onnx` |
| `DET_SIZES` | `96x96,512x512` (multi-scale, satu NMS global) |
| `DET_THRESHOLD` / `DET_NMS_THRESHOLD` | `0.5` / `0.4` |
| `SINGLE_FACE_SELECTION` | `largest` (`center_largest` opsional) |
| `MAX_CONCURRENCY` | `4` (satu session ONNX per model, dipakai bareng) |
| `INTRA_OP_THREADS` | `0` = auto (semua core). **Set 3–4 untuk server multiprosesor** — lihat catatan di bawah |
| `EXECUTION_PROVIDER` | auto: `CUDAExecutionProvider` kalau tersedia, else `CPUExecutionProvider` |
| `DEFAULT_THRESHOLD` | `0.4` (buat `/v1/compare`) |
| `MAX_DETECTED_FACES` | `100` |
| `MAX_IMAGE_BYTES` / `MAX_IMAGE_PIXELS` | `10MB` / `40MP` |
| `REQUEST_TIMEOUT_SECONDS` | `30` |
| `API_KEY` | kosong = auth mati |

## Tuning CPU (penting)

onnxruntime default memakai **semua core untuk setiap session**. Kalau
`MAX_CONCURRENCY` > 1, tiap request paralel menambah satu set thread penuh, jadi
12 core bisa berisi 48 thread yang saling berebut. Hasil benchmark di 12 vCPU:

| `INTRA_OP_THREADS` | `MAX_CONCURRENCY` | throughput | thread OS |
|---:|---:|---:|---:|
| auto | 4 | 4,9 req/s | 77 |
| 4 | 4 | 6,8 req/s | 16 |
| **3** | **8** | **9,0 req/s** | 11 |

`OMP_NUM_THREADS` **tidak** dihormati onnxruntime; harus `INTRA_OP_THREADS`.
Patokan awal: `INTRA_OP_THREADS ≈ cores / MAX_CONCURRENCY`, minimal 2.

## GPU / CUDA

Di Linux, `requirements.txt` memasang `onnxruntime-gpu`; dlib harus dibuild dengan
`DLIB_USE_CUDA=1` (lihat bagian Setup). Tanpa `EXECUTION_PROVIDER`, server memilih
CUDA otomatis kalau runtime menyediakannya, dan CPU kalau tidak.

Kalau environment lama masih memakai wheel CPU:

1. Ganti wheel ONNX runtime — **jangan** pasang dua sekaligus:
   ```bash
   pip uninstall -y onnxruntime
   pip install onnxruntime-gpu==1.20.2     # butuh CUDA 12 + cuDNN 9
   ```
2. Rebuild dlib dengan CUDA:
   ```bash
   DLIB_USE_CUDA=1 pip install --no-cache-dir --force-reinstall --no-deps dlib==20.0.1
   ```
3. Verifikasi kedua backend:
   ```bash
   curl -s localhost:9341/insightface/v1/system | python -m json.tool | grep -A3 sessions
   curl -s localhost:9341/dlib/v1/system | python -m json.tool | grep -E 'provider|cuda_available'
   ```
   `sessions[].providers` InsightFace harus memuat `CUDAExecutionProvider`; dlib
   harus `"provider": "CUDA"` dan `"cuda_available": true`.

Perilaku yang disengaja:
- `CUDAExecutionProvider` **diminta eksplisit** tapi tidak tersedia → gagal saat
  startup dengan pesan jelas. Bukan downgrade diam-diam.
- CUDA tersedia → `CPUExecutionProvider` ditambahkan di akhir daftar sebagai fallback
  per-node, supaya satu op yang tidak ada di GPU tidak menjatuhkan seluruh request.
- `ctx_id` tidak dipakai untuk memindah device; session provider yang menentukan.
  (Versi lama memakai `prepare(-1)` untuk CPU, yang akan membuang GPU.)

Contoh unit systemd GPU:
```ini
Environment=EXECUTION_PROVIDER=CUDAExecutionProvider
Environment=CUDA_VISIBLE_DEVICES=0
```

## Test

```bash
python test_engine.py   # engine vs model_zoo ground truth + provider checks
python test_api.py      # endpoint, error contract, auth (insightface)

# backend dlib
DLIB_MODELS_DIR="$HOME/.dlib-face/models" python test_dlib_api.py

# satu proses, dua prefix
MODELS_DIR="$HOME/.insightface/models/buffalo_l" \
DLIB_MODELS_DIR="$HOME/.dlib-face/models" \
python test_multi_api.py

# hit kedua backend bersamaan
BASE=http://127.0.0.1:9344 python test_multi_concurrent.py
```

Butuh model ada di `MODELS_DIR` / `DLIB_MODELS_DIR`. Gambar uji di `samples/`
(dari repo insightface, MIT).

## Kompatibilitas dengan InsightFace

Pipeline model identik bit-per-bit dengan `insightface` (bbox/landmark/score selisih 0,
cosine embedding 1.000000) — terbukti terhadap source master, bukan asumsi.
Lapisan REST mengikuti `insightface_server`, dengan pemotongan yang didokumentasikan.
Detail + tabel perbedaan: [COMPAT.md](COMPAT.md).

## Yang sengaja tidak dibawa

Collections, persons, search index, RTSP monitors, web UI, SQLite, model
manifest/licensing, i18n docs. Tambahkan hanya kalau memang butuh.

skipped: collections/search/monitors, add when butuh identifikasi massal atau streaming.
