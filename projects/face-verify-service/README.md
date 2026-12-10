# Face Verify Orchestrator

Service terpisah untuk alur **deteksi dulu, lalu compare** dalam satu request.
Service ini tidak memuat model dan tidak butuh GPU; ia memanggil backend
InsightFace yang sudah ada.

```
POST /v1/verify (source, target)
        │
        ├─► POST {BACKEND_URL}/v1/detect  (source)  ─┐ paralel
        ├─► POST {BACKEND_URL}/v1/detect  (target)  ─┘
        │        └─ kalau tidak ada wajah → 422 face_not_found (berhenti)
        │
        └─► POST {BACKEND_URL}/v1/compare (source, target)
                 └─ matched, similarity, threshold, source_face, target_face
```

Response menggabungkan hasil kedua tahap + timing per tahap.

## Endpoint

| Method | Path | Body | Fungsi |
|---|---|---|---|
| GET | `/health` | – | readiness + status backend |
| GET | `/v1/health` | – | sama dengan `/health` |
| GET | `/v1/system` | – | config service + `/v1/system` backend |
| POST | `/v1/verify` | `source`, `target`, `threshold?` | detect lalu compare |

`source`/`target` = multipart file (JPEG/PNG/WebP/BMP).
Swagger: `http://127.0.0.1:9343/docs`.

## Contoh

```bash
curl -s -X POST http://127.0.0.1:9343/v1/verify \
  -F "source=@samples/Rob_Lowe_0001.jpg" \
  -F "target=@samples/Rob_Lowe_0002.jpg" \
  -F "threshold=0.4"
```

```json
{
  "matched": true,
  "similarity": 0.6643,
  "threshold": 0.4,
  "detection": {
    "source": {"face_count": 1, "top_face": {"bbox": {}, "quality": {}}, "processing_ms": 120.1},
    "target": {"face_count": 1, "top_face": {"bbox": {}, "quality": {}}, "processing_ms": 118.7}
  },
  "comparison": {"matched": true, "similarity": 0.6643, "threshold": 0.4},
  "timings": {"detect_ms": 130.2, "compare_ms": 115.4, "total_ms": 250.9},
  "request_id": "..."
}
```

Kalau salah satu gambar tidak punya wajah, service berhenti setelah tahap
deteksi dan mengembalikan:

```json
{"error":{"code":"face_not_found","message":"No usable face was detected in target.","details":{"side":"target"}},"request_id":"..."}
```

## Docker

Backend InsightFace harus jalan dulu di `:9341`.

```bash
docker build -t face-verify:latest .
docker run -d --name face-verify --network host \
  -e BACKEND_URL=http://127.0.0.1:9341 \
  face-verify:latest
```

`--network host` membuat container bisa memanggil `127.0.0.1:9341`.
Alternatif bridge:

```bash
docker run -d --name face-verify -p 9343:9343 \
  --add-host=host.docker.internal:host-gateway \
  -e BACKEND_URL=http://host.docker.internal:9341 \
  face-verify:latest
```

## Konfigurasi (env)

| Env | Default | Keterangan |
|---|---|---|
| `BACKEND_URL` | `http://127.0.0.1:9341` | URL service InsightFace |
| `BACKEND_API_KEY` | kosong | Bearer key untuk backend (kalau backend pakai `API_KEY`) |
| `API_KEY` | kosong | Bearer key untuk service ini |
| `REQUEST_TIMEOUT_SECONDS` | `60` | timeout total request |
| `MAX_IMAGE_BYTES` | `10485760` | batas per file (10 MB) |
| `MAX_FACES` | `5` | `max_faces` saat tahap deteksi |

## Test

Dengan service berjalan:

```bash
pip install -r requirements.txt
python test_verify.py
```

Atau manual:

```bash
curl -s http://127.0.0.1:9343/health | python3 -m json.tool
curl -s -X POST http://127.0.0.1:9343/v1/verify \
  -F "source=@samples/Rob_Lowe_0001.jpg" \
  -F "target=@samples/Rob_Lowe_0002.jpg"
```

## Catatan desain

- Tahap deteksi di sini **memang duplikat** dengan deteksi internal
  `/v1/compare`; tujuannya supaya klien mendapat hasil deteksi per gambar dan
  request tanpa wajah gagal lebih awal. Kalau butuh satu kali deteksi saja,
  panggil `/v1/compare` langsung ke backend.
- Timeout total dibatasi `REQUEST_TIMEOUT_SECONDS`; backend punya timeout
  sendiri (`REQUEST_TIMEOUT_SECONDS` di service InsightFace).
- Error backend diteruskan dengan `code` dan HTTP status yang sama
  (`face_not_found` 422, `image_too_large` 413, dst.). Backend mati → 502
  `backend_unavailable`.
