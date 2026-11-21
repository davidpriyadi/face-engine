# Face API

Self-hosted face detection / comparison / embeddings. Port dari
[insightface server](https://github.com/deepinsight/insightface/tree/master/server/backend/insightface_server),
dipotong jadi 3 endpoint inti. Tanpa UI, tanpa database, tanpa collections/monitors/liveness.

Model: SCRFD `det_10g.onnx` + ArcFace `w600k_r50.onnx` (buffalo_l), 512-dim embedding.

## Setup

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

Model buffalo_l (~330MB, tidak di-commit) diunduh sekali:

```bash
python -c "from insightface.app import FaceAnalysis; FaceAnalysis(name='buffalo_l', root='~/.insightface')"
```

Atau taruh manual: `det_10g.onnx` + `w600k_r50.onnx` di satu direktori, lalu set `MODELS_DIR`.

## Jalan

```bash
python -m uvicorn app:app --host 0.0.0.0 --port 9341
```

Swagger: `http://<ip-vm>:9341/docs`

Sebagai service permanen (biar hidup lagi tiap reboot):

```bash
cp face-api.service /etc/systemd/system/
systemctl daemon-reload && systemctl enable --now face-api
```

Edit `WorkingDirectory`/`ExecStart` di unit kalau path repo bukan `/root/face-api`.


## Endpoint

| Method | Path | Body | Fungsi |
|---|---|---|---|
| GET | `/v1/health` | – | liveness/readiness, tanpa auth |
| GET | `/v1/system` | – | info model + config aktif |
| POST | `/v1/detect` | `image`, `max_faces?` | deteksi saja, tanpa embedding |
| POST | `/v1/embeddings` | `image` | 1 wajah terpilih + embedding 512-dim L2-normalized |
| POST | `/v1/compare` | `source`, `target`, `threshold?` | cosine similarity + `matched` |

`image`/`source`/`target` = multipart file (JPEG/PNG/WebP/BMP).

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
| `EXECUTION_PROVIDER` | `CPUExecutionProvider` (`CUDAExecutionProvider` didukung) |
| `DEFAULT_THRESHOLD` | `0.4` (buat `/v1/compare`) |
| `MAX_DETECTED_FACES` | `100` |
| `MAX_IMAGE_BYTES` / `MAX_IMAGE_PIXELS` | `10MB` / `40MP` |
| `API_KEY` | kosong = auth mati |

## Test

```bash
python test_engine.py   # engine vs model_zoo ground truth (agreement 1.0)
python test_api.py      # semua endpoint + error contract + auth
```

Butuh model ada di `MODELS_DIR`. Gambar uji di `samples/` (dari repo insightface, MIT).

## Kompatibilitas dengan InsightFace

Pipeline model identik bit-per-bit dengan `insightface` (bbox/landmark/score selisih 0,
cosine embedding 1.000000) — terbukti terhadap source master, bukan asumsi.
Lapisan REST mengikuti `insightface_server`, dengan pemotongan yang didokumentasikan.
Detail + tabel perbedaan: [COMPAT.md](COMPAT.md).

## Yang sengaja tidak dibawa

Collections, persons, search index, RTSP monitors, liveness addon, web UI, SQLite,
model manifest/licensing, i18n docs. Tambahkan hanya kalau memang butuh.

skipped: collections/search/monitors/liveness, add when butuh identifikasi massal atau anti-spoof.
