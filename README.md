# Face API

Self-hosted face detection / comparison / embeddings. Port dari
[insightface server](https://github.com/deepinsight/insightface/tree/master/server/backend/insightface_server),
dipotong jadi 3 endpoint inti + liveness anti-spoof. Tanpa UI, tanpa database,
tanpa collections/monitors.

Model: SCRFD `det_10g.onnx` + ArcFace `w600k_r50.onnx` (buffalo_l), 512-dim embedding,
plus addon `liveness.onnx` (1.4MB, SHA256 dipatok) untuk anti-spoof.

## Struktur

Layout mengikuti `insightface_server` (satu paket per tanggung jawab), hanya bagian
yang dipakai:

```
app.py                     entry point uvicorn (app:app)
faceapi/
  app.py                   factory: lifespan, middleware, exception handler, router
  config.py                Settings + validasi env
  errors.py                ServiceError/ApiError/LivenessError (bawa code+status)
  api/
    auth.py                Bearer key opsional, constant-time
    envelope.py            response + request_id
    routes.py              4 route HTTP
  inference/
    base.py                provider selection, parse_sizes, l2, cosine
    types.py               dataclass Face
    concurrency.py         Limiter (bounding)
    quality.py             sharpness/brightness/pose
    detector.py            SCRFD multi-size + NMS global
    recognizer.py          ArcFace + norm_crop
    liveness.py            addon anti-spoof 80x80
    engine.py              orkestrasi detect -> liveness -> embed
  services/
    images.py              decode upload (batas byte/pixel, EXIF)
    presentation.py        wire format wajah
    selection.py           pilih wajah / error liveness
```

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

## Liveness (anti-spoof)

Mati secara default. Nyalakan dengan `LIVENESS=on`. Model diunduh otomatis sekali ke
`<MODELS_DIR>/addons/liveness.onnx` (SHA256 `87a9ac1d…c4afdb`), atau set `LIVENESS_MODEL`
ke path lain.

Tiap wajah mendapat field tambahan:

```json
"liveness": {"status":"ok","is_live":true,"live_score":0.9843}
"liveness": {"status":"input_rejected","is_live":null,"live_score":null,
             "reason":"Insufficient image area around the face for liveness detection. ..."}
```

- `LIVENESS_MODE=normal` (default): wajah palsu/`input_rejected` **memblokir** pengenalan →
  HTTP 422 `liveness_fake` / `liveness_input_rejected`, `error.details.liveness` berisi hasilnya.
- `LIVENESS_MODE=observe`: pengenalan tetap jalan, `liveness` ikut dilaporkan di response.
- `LIVENESS_COMPARE_SCOPE=both|source|target` menentukan sisi mana yang dicek di `/v1/compare`;
  error menyertakan `error.details.side`.
- `LIVENESS_THRESHOLD` default `0.8` (skor probabilitas live dari model).
- `input_rejected` = crop wajah terlalu banyak keluar frame (>30% area hilang), jadi model
  tidak diberi piksel padding palsu. Bukan error model, cukup minta user mundur dari kamera.

`/v1/detect` **tidak** diblokir: liveness tetap dilaporkan per wajah supaya caller bisa
melihat skor walau wajahnya palsu.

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
| 422 | `liveness_fake` | liveness aktif mode normal, wajah terdeteksi palsu |
| 422 | `liveness_input_rejected` | crop wajah keluar frame >30%, tak bisa dinilai |
| 503 | `request_timeout` | lewat `REQUEST_TIMEOUT_SECONDS` |
| 503 | `liveness_unavailable` | model liveness gagal dijalankan |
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
| `EXECUTION_PROVIDER` | `CPUExecutionProvider` (atau `CUDAExecutionProvider`) |
| `DEFAULT_THRESHOLD` | `0.4` (buat `/v1/compare`) |
| `MAX_DETECTED_FACES` | `100` |
| `MAX_IMAGE_BYTES` / `MAX_IMAGE_PIXELS` | `10MB` / `40MP` |
| `REQUEST_TIMEOUT_SECONDS` | `30` |
| `LIVENESS` | `off` (`on` = evaluasi tiap wajah) |
| `LIVENESS_THRESHOLD` | `0.8` |
| `LIVENESS_MODE` | `normal` (`observe` = lapor saja) |
| `LIVENESS_COMPARE_SCOPE` | `both` (`source` / `target`) |
| `LIVENESS_MODEL` | kosong = `<MODELS_DIR>/addons/liveness.onnx` |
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
Angka lengkap + cara reproduksi: [bench/REPORT.md](bench/REPORT.md).

## GPU / CUDA

Kode sudah siap GPU: provider dipilih dari env, bukan di-hardcode, dan setiap session
melaporkan provider yang benar-benar dipakai.

1. Ganti wheel ONNX runtime — **jangan** pasang dua sekaligus:
   ```bash
   pip uninstall -y onnxruntime
   pip install onnxruntime-gpu==1.20.1     # butuh CUDA 12 + cuDNN
   ```
2. Set provider:
   ```bash
   EXECUTION_PROVIDER=CUDAExecutionProvider
   ```
3. Verifikasi:
   ```bash
   curl -s localhost:9341/v1/system | python -m json.tool | grep -A3 sessions
   ```
   `sessions[].providers` harus mulai dengan `CUDAExecutionProvider`. Kalau masih CPU,
   server menolak start (tidak diam-diam turun ke CPU).

Perilaku yang disengaja:
- `CUDAExecutionProvider` **tidak tersedia** + diminta → gagal saat startup dengan pesan
  jelas. Bukan downgrade diam-diam.
- CUDA tersedia → `CPUExecutionProvider` ditambahkan di akhir daftar sebagai fallback
  per-node, supaya satu op yang tidak ada di GPU tidak menjatuhkan seluruh request.
- `ctx_id` tidak dipakai untuk memindah device; session provider yang menentukan.
  (Versi lama memakai `prepare(-1)` untuk CPU, yang akan membuang GPU.)
- Liveness ikut provider yang sama, jadi GPU dipakai juga oleh anti-spoof.

Contoh unit systemd GPU:
```ini
Environment=EXECUTION_PROVIDER=CUDAExecutionProvider
Environment=CUDA_VISIBLE_DEVICES=0
```

## Test

```bash
python test_engine.py   # engine vs model_zoo ground truth + liveness checks
python test_api.py      # endpoint, error contract, auth, liveness normal/observe
```

Butuh model ada di `MODELS_DIR`. Gambar uji di `samples/` (dari repo insightface, MIT).

## Kompatibilitas dengan InsightFace

Pipeline model identik bit-per-bit dengan `insightface` (bbox/landmark/score selisih 0,
cosine embedding 1.000000) — terbukti terhadap source master, bukan asumsi.
Lapisan REST mengikuti `insightface_server`, dengan pemotongan yang didokumentasikan.
Detail + tabel perbedaan: [COMPAT.md](COMPAT.md).

## Yang sengaja tidak dibawa

Collections, persons, search index, RTSP monitors, web UI, SQLite, model
manifest/licensing, i18n docs. Tambahkan hanya kalau memang butuh.

skipped: collections/search/monitors, add when butuh identifikasi massal atau streaming.
