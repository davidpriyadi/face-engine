# Dlib Face API

Backend dlib memakai API/service yang sama dengan insightface. Yang berbeda hanya
implementasi inference dan config-nya:

| | InsightFace | Dlib |
|---|---|---|
| Shared API/service | `core/` | `core/` |
| Paket backend | `engines/insightface/` | `engines/dlib/` |
| Entry point | `app.py` (`FACE_BACKEND=insightface`) | `app.py` (`FACE_BACKEND=dlib`) |
| Port default | `9341` | `9342` |
| Config | env tanpa prefix | env `DLIB_*` |
| Detector | SCRFD ONNX | dlib HOG / CNN MMOD |
| Landmark | 5 titik | 68 titik (5 titik diturunkan untuk API) |
| Embedding | 512-dim | 128-dim |
| Docker | `Dockerfile` (satu image, CPU/GPU via build-arg) | `Dockerfile` (sama) |
| Satu port berdua | `FACE_BACKEND=multi` (default image) | `/dlib/v1/...` |

Kontrak backend ada di `core/contracts.py`:

```python
class Backend(Protocol):
    def startup(self) -> None: ...
    def close(self) -> None: ...
    def analyze(self, image, *, require_embeddings, max_faces, single_face): ...
    def similarity(self, left, right) -> float: ...
    def summary(self) -> dict: ...
    def session_report(self) -> list[dict]: ...
```

`engines/insightface` dan `engines/dlib` tidak saling import; keduanya hanya
bergantung pada `core`. Keduanya bisa berjalan bersamaan di host yang sama.

## Model

Dua model wajib + satu model opsional untuk detector CNN:

| File | Ukuran | Fungsi |
|---|---:|---|
| `shape_predictor_68_face_landmarks.dat` | ~100 MB | landmark 68 titik |
| `dlib_face_recognition_resnet_model_v1.dat` | ~22 MB | embedding 128-dim |
| `mmod_human_face_detector.dat` | ~0,7 MB | detector CNN (opsional) |

Download manual:

```bash
mkdir -p ~/.dlib-face/models
cd ~/.dlib-face/models
curl -fLO https://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2
curl -fLO https://dlib.net/files/dlib_face_recognition_resnet_model_v1.dat.bz2
curl -fLO https://dlib.net/files/mmod_human_face_detector.dat.bz2
bzip2 -d ./*.bz2
```

## Local

```bash
python -m venv .venv
. .venv/bin/activate

# Linux GPU (CUDA 12 + cuDNN 9): onnxruntime-gpu + dlib CUDA
DLIB_USE_CUDA=1 pip install -r requirements.txt

# macOS / CPU-only
pip install -r requirements.txt

FACE_BACKEND=dlib DLIB_MODELS_DIR="$HOME/.dlib-face/models" DLIB_DETECTOR=cnn \
  python -m uvicorn app:app --host 0.0.0.0 --port 9342
```

`dlib` official dibuild dari source, jadi butuh CMake + compiler C++:

```bash
# Debian/Ubuntu
sudo apt-get install -y build-essential cmake libopenblas-dev liblapack-dev libx11-dev
# macOS
brew install cmake
```

Swagger: `http://127.0.0.1:9342/docs`

### Bareng InsightFace di satu port

```bash
FACE_BACKEND=multi \
  MODELS_DIR="$HOME/.insightface/models/buffalo_l" \
  DLIB_MODELS_DIR="$HOME/.dlib-face/models" \
  EXECUTION_PROVIDER=CUDAExecutionProvider \
  DLIB_DETECTOR=cnn \
  python -m uvicorn app:app --host 0.0.0.0 --port 9341
```

Path:

```text
/insightface/v1/detect
/insightface/v1/embeddings
/insightface/v1/compare
/dlib/v1/detect
/dlib/v1/embeddings
/dlib/v1/compare
```

Environment yang sama sudah mencakup kedua backend: `pip install -r requirements.txt`.
Untuk Docker, satu image sudah berisi kedua backend.

## Docker

Model diunduh saat build dan ikut ke dalam image. Image default sekarang GPU dan
menjalankan `FACE_BACKEND=multi` di port `9341`:

```bash
docker build -t face-api:gpu .
docker run --rm --gpus all -p 9341:9341 face-api:gpu
```

CPU build memakai build-arg override (lihat [README.md](README.md#docker)).

Dlib-only dari image yang sama (port host `9342`, path `/v1/*`):

```bash
docker run --rm --gpus all -p 9342:9341 -e FACE_BACKEND=dlib face-api:gpu
```

Detector CNN (default image GPU, dan yang membuat deteksi dlib memakai GPU):

```bash
docker run --rm --gpus all -p 9341:9341 -e DLIB_DETECTOR=cnn face-api:gpu
```

Kalau pakai `DLIB_DETECTOR=hog`, deteksinya tetap CPU walau image GPU.

Override model URL memakai `--build-arg SHAPE_PREDICTOR_URL=...`.

## Konfigurasi

| Env | Default | Keterangan |
|---|---|---|
| `DLIB_MODELS_DIR` | `/models/dlib` | direktori tiga file model |
| `DLIB_SHAPE_PREDICTOR_FILE` | `shape_predictor_68_face_landmarks.dat` | nama file landmark |
| `DLIB_RECOGNIZER_FILE` | `dlib_face_recognition_resnet_model_v1.dat` | nama file embedding |
| `DLIB_DETECTOR` | `cnn` | `cnn` (GPU) atau `hog` (CPU) |
| `DLIB_CNN_MODEL_FILE` | `mmod_human_face_detector.dat` | dipakai kalau detector `cnn` |
| `DLIB_UPSAMPLE` | `1` | upsample detector HOG/CNN |
| `DLIB_DETECTION_THRESHOLD` | `0.0` | skor minimum deteksi |
| `DLIB_SINGLE_FACE_SELECTION` | `largest` | `largest` atau `center_largest` |
| `DLIB_MAX_CONCURRENCY` | `1` | batas inference paralel |
| `DLIB_NUM_JITTERS` | `0` | jitter descriptor; 0 = deterministik |
| `DLIB_DEFAULT_THRESHOLD` | `0.4` | threshold similarity `/v1/compare` (setara distance 0.6) |
| `DLIB_MAX_DETECTED_FACES` | `100` | cap hasil deteksi |
| `DLIB_MAX_IMAGE_BYTES` | `10485760` | 10 MB |
| `DLIB_MAX_IMAGE_PIXELS` | `40000000` | 40 MP |
| `DLIB_REQUEST_TIMEOUT_SECONDS` | `30` | timeout request |
| `DLIB_API_KEY` | kosong | Bearer key opsional |

## API

Endpoint dan envelope sama dengan service insightface:

- `GET /v1/health`
- `GET /v1/system`
- `POST /v1/detect`
- `POST /v1/embeddings`
- `POST /v1/compare`

Perbedaan yang disengaja:

- `embedding` berisi **128** float dlib, bukan 512; nilainya tidak dinormalisasi
  karena dlib memakai Euclidean distance.
- `model.backend` bernilai `"dlib"`; `model.detector` bernilai `hog`/`cnn`.
- Landmark yang dikembalikan tetap 5 titik; 68 titik internal hanya dipakai model.
- `/v1/compare` mengembalikan `similarity = 1 - euclidean_distance`. Default
  threshold `0.4`, setara dengan distance dlib `0.6`.

## Test

Dengan model tersedia:

```bash
DLIB_MODELS_DIR="$HOME/.dlib-face/models" \
  .venv/bin/python test_dlib_api.py
```
