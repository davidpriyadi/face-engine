# Face API — dlib

Self-hosted face detection / comparison / embeddings, **dlib saja**
(HOG/CNN detector + 68-point landmarks + ResNet 128-dim).
Tidak ada InsightFace, tidak ada ONNX Runtime.

API dan service logic ada di `core/`; backend inference ada di
`engines/dlib/`. Project ini standalone: `pip install -r requirements.txt`
lalu `uvicorn app:app`.

## Endpoint

| Method | Path | Body | Fungsi |
|---|---|---|---|
| GET | `/v1/health` | – | readiness, tanpa auth |
| GET | `/v1/system` | – | info model, provider, concurrency |
| POST | `/v1/detect` | `image`, `max_faces?` | deteksi saja |
| POST | `/v1/embeddings` | `image`, `all_faces?`, `max_faces?` | 1 wajah (default) atau semua wajah + embedding 128-dim |
| POST | `/v1/compare` | `source`, `target`, `threshold?` | `1 - euclidean_distance` + `matched` |

`image`/`source`/`target` = multipart file (JPEG/PNG/WebP/BMP).
Swagger: `http://127.0.0.1:9342/docs`.

### Foto grup (banyak wajah)

Default `/v1/embeddings` tetap **satu** wajah. Untuk foto grup, kirim
`all_faces=true`:

```bash
curl -s -X POST http://127.0.0.1:9342/v1/embeddings \
  -F "image=@group.jpg" \
  -F "all_faces=true" \
  -F "max_faces=100"
```

Response sama bentuknya dengan InsightFace, embedding 128-dim:

```json
{
  "faces": [
    {"bbox": {...}, "landmarks": [...], "quality": {...}, "embedding": [128 floats]}
  ],
  "detected_faces": 3,
  "image": {"width": 1724, "height": 600, "sha256": "..."},
  "model": {...},
  "processing_ms": 679.1,
  "request_id": "..."
}
```

Catatan:
- `detected_faces` = semua wajah terdeteksi; `faces` = yang punya embedding.
- Foto grup tanpa wajah → HTTP 200 dengan `faces: []`.
- Ingat batas `DLIB_MAX_IMAGE_PIXELS` (default 2 MP di container rekomendasi):
  foto grup resolusi tinggi bisa ditolak `413` sebelum masuk GPU.
- Tanpa `all_faces`, perilaku lama tidak berubah (1 wajah, 422 kalau kosong).

## Docker (GPU, default)

Butuh NVIDIA Container Toolkit, CUDA 12 + cuDNN 9. Build pertama lama karena
`dlib==20.0.1` dikompilasi dari source dengan CUDA.

```bash
docker build -t face-api-dlib:gpu .
docker run -d --name face-api-dlib --gpus all -p 9342:9341 face-api-dlib:gpu
```

Image default: `DLIB_DETECTOR=cnn`, `DLIB_UPSAMPLE=1`, `DLIB_MAX_CONCURRENCY=1`.

## Docker (CPU)

```bash
docker build \
  --build-arg BASE_IMAGE=python:3.10-slim-bookworm \
  --build-arg BUILDER_BASE_IMAGE=python:3.10-slim-bookworm \
  --build-arg DLIB_USE_CUDA=OFF \
  -t face-api-dlib:cpu .

docker run -d --name face-api-dlib -p 9342:9341 \
  -e DLIB_DETECTOR=hog \
  face-api-dlib:cpu
```

## Model dari host (tanpa download saat build)

```bash
docker run -d --name face-api-dlib --gpus all -p 9342:9341 \
  -v "$HOME/.dlib-face/models:/models/dlib:ro" \
  face-api-dlib:gpu
```

## Konfigurasi (env)

| Env | Default | Keterangan |
|---|---|---|
| `DLIB_MODELS_DIR` | `/models/dlib` | direktori tiga file model |
| `DLIB_SHAPE_PREDICTOR_FILE` | `shape_predictor_68_face_landmarks.dat` | landmark 68 titik |
| `DLIB_RECOGNIZER_FILE` | `dlib_face_recognition_resnet_model_v1.dat` | embedding 128-dim |
| `DLIB_DETECTOR` | `cnn` | `cnn` (GPU) atau `hog` (CPU) |
| `DLIB_CNN_MODEL_FILE` | `mmod_human_face_detector.dat` | dipakai kalau detector `cnn` |
| `DLIB_UPSAMPLE` | `1` | upsample detector (0 = hemat VRAM) |
| `DLIB_DETECTION_THRESHOLD` | `0.0` | skor minimum deteksi |
| `DLIB_SINGLE_FACE_SELECTION` | `largest` | `largest` atau `center_largest` |
| `DLIB_MAX_CONCURRENCY` | `1` | batas inference paralel |
| `DLIB_NUM_JITTERS` | `0` | jitter descriptor; 0 = deterministik |
| `DLIB_DEFAULT_THRESHOLD` | `0.4` | threshold `/v1/compare` (setara distance 0.6) |
| `DLIB_MAX_DETECTED_FACES` | `100` | cap hasil deteksi |
| `DLIB_MAX_IMAGE_BYTES` | `10485760` | 10 MB |
| `DLIB_MAX_IMAGE_PIXELS` | `40000000` | 40 MP |
| `DLIB_REQUEST_TIMEOUT_SECONDS` | `30` | timeout request |
| `DLIB_API_KEY` | kosong | Bearer key opsional |

## Catatan VRAM (penting)

Detector dlib CNN memproses gambar pada **resolusi asli**, jadi VRAM naik
mengikuti ukuran gambar dan **tidak turun** sampai container di-restart
(high-water mark allocator CUDA/cuDNN). Hasil ukur:

| Input | VRAM proses |
|---|---:|
| idle | ±578 MiB |
| 640×480 | 796 MiB |
| 1280×960 | 1.406 MiB |
| 1920×1440 | 2.424 MiB |
| 3000×2250 | 5.052 MiB |

Batas default 40 MP bisa meminta ±26 GB VRAM (OOM di GPU 12 GB). Mitigasi:

```bash
docker run -d --name face-api-dlib --gpus all -p 9342:9341 \
  -e DLIB_UPSAMPLE=0 \
  -e DLIB_MAX_IMAGE_PIXELS=2000000 \
  face-api-dlib:gpu
```

- `DLIB_UPSAMPLE=0` memotong pemakaian VRAM detector kira-kira 4×.
- `DLIB_MAX_IMAGE_PIXELS=2000000` menolak gambar > 2 MP dengan `413`
  sebelum masuk GPU.
- Alternatif: `-e DLIB_DETECTOR=hog` (deteksi di CPU, VRAM dlib ±0).

## Test

```bash
DLIB_MODELS_DIR="$HOME/.dlib-face/models" python test_dlib_api.py
```

Smoke test cepat:

```bash
curl -s localhost:9342/health
curl -s -X POST localhost:9342/v1/detect -F "image=@samples/jntm.jpg" -F "max_faces=5"
curl -s -X POST localhost:9342/v1/compare \
  -F "source=@samples/Rob_Lowe_0001.jpg" -F "target=@samples/Rob_Lowe_0002.jpg"
```

## Setup lokal

```bash
python -m venv .venv && . .venv/bin/activate

# Linux GPU (CUDA 12 + cuDNN 9): dlib dibuild dengan CUDA
DLIB_USE_CUDA=1 pip install -r requirements.txt

# macOS / CPU-only
pip install -r requirements.txt

DLIB_MODELS_DIR="$HOME/.dlib-face/models" DLIB_DETECTOR=cnn \
  python -m uvicorn app:app --host 0.0.0.0 --port 9342
```

`dlib` official dibuild dari source, jadi butuh CMake + compiler C++:

```bash
# Debian/Ubuntu
sudo apt-get install -y build-essential cmake libopenblas-dev liblapack-dev libx11-dev
# macOS
brew install cmake
```

## Model

| File | Ukuran | Fungsi |
|---|---:|---|
| `shape_predictor_68_face_landmarks.dat` | ~100 MB | landmark 68 titik |
| `dlib_face_recognition_resnet_model_v1.dat` | ~22 MB | embedding 128-dim |
| `mmod_human_face_detector.dat` | ~0,7 MB | detector CNN |

Download manual:

```bash
mkdir -p ~/.dlib-face/models && cd ~/.dlib-face/models
curl -fLO https://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2
curl -fLO https://dlib.net/files/dlib_face_recognition_resnet_model_v1.dat.bz2
curl -fLO https://dlib.net/files/mmod_human_face_detector.dat.bz2
bzip2 -d ./*.bz2
```
