# Face API — InsightFace

Self-hosted face detection / comparison / embeddings, **InsightFace saja**
(SCRFD `det_10g.onnx` + ArcFace `w600k_r50.onnx`, 512-dim embedding).
Tidak ada dlib, tidak ada ONNX/dlib CUDA compile.

API dan service logic ada di `core/`; backend inference ada di
`engines/insightface/`. Project ini standalone: `pip install -r requirements.txt`
lalu `uvicorn app:app`.

## Endpoint

| Method | Path | Body | Fungsi |
|---|---|---|---|
| GET | `/v1/health` | – | readiness, tanpa auth |
| GET | `/v1/system` | – | info model, provider, concurrency |
| POST | `/v1/detect` | `image`, `max_faces?` | deteksi saja |
| POST | `/v1/embeddings` | `image`, `all_faces?`, `max_faces?` | 1 wajah (default) atau semua wajah + embedding 512-dim |
| POST | `/v1/compare` | `source`, `target`, `threshold?` | cosine similarity + `matched` |

`image`/`source`/`target` = multipart file (JPEG/PNG/WebP/BMP).
Swagger: `http://127.0.0.1:9341/docs`.

### Foto grup (banyak wajah)

Default `/v1/embeddings` tetap mengembalikan **satu** wajah. Untuk foto grup /
absensi, kirim `all_faces=true`:

```bash
curl -s -X POST http://127.0.0.1:9341/v1/embeddings \
  -F "image=@group.jpg" \
  -F "all_faces=true" \
  -F "max_faces=100"
```

Response berisi satu entri per wajah yang punya embedding:

```json
{
  "faces": [
    {"bbox": {...}, "landmarks": [...], "quality": {...}, "embedding": [512 floats]},
    {"bbox": {...}, "landmarks": [...], "quality": {...}, "embedding": [512 floats]}
  ],
  "detected_faces": 2,
  "image": {"width": 1724, "height": 600, "sha256": "..."},
  "model": {...},
  "processing_ms": 104.8,
  "request_id": "..."
}
```

- `detected_faces` = semua wajah terdeteksi; `faces` = yang punya embedding
  (wajah tanpa landmark dilewati).
- Foto grup tanpa wajah → HTTP 200 dengan `faces: []` (bukan 422).
- `max_faces` dibatasi 1–100 dan `MAX_DETECTED_FACES`.
- Tanpa `all_faces`, perilaku lama tidak berubah (1 wajah, 422 kalau kosong).

## Docker (GPU, default)

Butuh NVIDIA Container Toolkit, CUDA 12 + cuDNN 9.

```bash
docker build -t face-api-insightface:gpu .
docker run -d --name face-api-insightface --gpus all -p 9341:9341 face-api-insightface:gpu
```

Image default memakai `EXECUTION_PROVIDER=CUDAExecutionProvider`. VRAM
InsightFace tetap ±580 MiB berapa pun resolusi input, karena detektor selalu
resize ke `96x96` + `512x512` dan recognizer ke `112x112`.

## Docker (CPU)

```bash
docker build \
  --build-arg BASE_IMAGE=python:3.10-slim-bookworm \
  --build-arg ONNXRUNTIME_PACKAGE=onnxruntime==1.20.1 \
  -t face-api-insightface:cpu .

docker run -d --name face-api-insightface -p 9341:9341 \
  -e EXECUTION_PROVIDER=CPUExecutionProvider \
  face-api-insightface:cpu
```

## Model dari host (tanpa download saat build)

```bash
docker run -d --name face-api-insightface --gpus all -p 9341:9341 \
  -v "$HOME/.insightface/models/buffalo_l:/models/buffalo_l:ro" \
  face-api-insightface:gpu
```

## Konfigurasi (env)

| Env | Default |
|---|---|
| `MODELS_DIR` | `/models/buffalo_l` (Docker), `/root/.insightface/models/buffalo_l` (lokal) |
| `DET_FILE` / `REC_FILE` | `det_10g.onnx` / `w600k_r50.onnx` |
| `DET_SIZES` | `96x96,512x512` |
| `DET_THRESHOLD` / `DET_NMS_THRESHOLD` | `0.5` / `0.4` |
| `SINGLE_FACE_SELECTION` | `largest` |
| `MAX_CONCURRENCY` | `4` (Docker: `8`) |
| `INTRA_OP_THREADS` | `0` = auto |
| `EXECUTION_PROVIDER` | auto CUDA, fallback CPU |
| `DEFAULT_THRESHOLD` | `0.4` |
| `MAX_DETECTED_FACES` | `100` |
| `MAX_IMAGE_BYTES` / `MAX_IMAGE_PIXELS` | `10 MB` / `40 MP` |
| `REQUEST_TIMEOUT_SECONDS` | `30` |
| `API_KEY` | kosong = auth mati |

## Test

Dengan model tersedia:

```bash
python test_engine.py   # engine vs model_zoo ground truth
python test_api.py      # endpoint, error contract, auth
```

Atau smoke test cepat:

```bash
curl -s localhost:9341/health
curl -s -X POST localhost:9341/v1/detect -F "image=@samples/jntm.jpg" -F "max_faces=5"
curl -s -X POST localhost:9341/v1/compare \
  -F "source=@samples/Rob_Lowe_0001.jpg" -F "target=@samples/Rob_Lowe_0002.jpg"
```

## Setup lokal

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
MODELS_DIR="$HOME/.insightface/models/buffalo_l" \
  python -m uvicorn app:app --host 0.0.0.0 --port 9341
```

## Kompatibilitas

Pipeline model identik dengan `insightface` model_zoo (bbox/landmark/score
selisih 0, cosine 1.0). Detail: [COMPAT.md](COMPAT.md).
