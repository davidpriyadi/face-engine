# Review: split projects + verify orchestrator

Branch ini **hanya menambah folder `projects/`**. Tidak ada file lama yang
diubah, dihapus, atau dipindahkan. Silakan cek dengan:

```bash
git diff --stat feature/face-api-refactoring...review/face-engine-split
git diff feature/face-api-refactoring...review/face-engine-split -- . ':!projects'
```

Perintah kedua harus kosong.

## Isi

| Folder | Isi | Port host |
|---|---|---|
| `projects/face-api-insightface/` | project standalone InsightFace (SCRFD + ArcFace) | 9341 |
| `projects/face-api-dlib/` | project standalone dlib (HOG/CNN + ResNet) | 9342 |
| `projects/face-verify-service/` | orchestrator `/v1/verify`: detect lalu compare | 9343 |

Masing-masing punya `core/`, backend sendiri, `Dockerfile`, `requirements.txt`,
README, test, dan samples.

## Perubahan pada dua project split

Dibanding kode asli, **hanya** `core/api/routes.py` yang berubah (ditambah
parameter `all_faces` dan `max_faces` di `POST /v1/embeddings`). Diff lengkap:
[`all_faces.diff`](all_faces.diff).

Yang **tidak** berubah:

- `engines/insightface/` dan `engines/dlib/` identik dengan asli.
- Semua file `core/` lain identik.
- Default `all_faces=false` → perilaku lama tetap: 1 wajah, 422 kalau kosong.
- Detector, recognizer, threshold, selection, `/v1/compare`, `/v1/detect`
  tidak disentuh.

Mode baru:

```bash
curl -X POST http://127.0.0.1:9341/v1/embeddings \
  -F "image=@group.jpg" -F "all_faces=true" -F "max_faces=100"
```

Response berisi `faces[]` (satu per wajah yang punya embedding),
`detected_faces`, `image`, `model`, `processing_ms`. Foto grup tanpa wajah
mengembalikan HTTP 200 dengan `faces: []`.

## Orchestrator `/v1/verify`

`projects/face-verify-service/` memanggil backend InsightFace:

```
source+target → /v1/detect source + target (paralel)
              → /v1/compare
              → matched + similarity + detection + timings
```

Jalankan:

```bash
cd projects/face-api-insightface
docker build -t face-api-insightface:gpu .
docker run -d --name face-api-insightface --gpus all -p 9341:9341 face-api-insightface:gpu

cd ../face-verify-service
docker build -t face-verify:latest .
docker run -d --name face-verify --network host \
  -e BACKEND_URL=http://127.0.0.1:9341 face-verify:latest
```

## Hasil test terakhir

- `face-api-insightface` + `face-api-dlib`: `/v1/health` ready, provider CUDA.
- `all_faces=true`: foto grup 3 orang → 3 embedding (512-dim / 128-dim).
- Default embeddings tetap 1 wajah; compare & detect lama tetap sama.
- `face-verify-service`: 17/17 test lulus (health, verify, threshold,
  invalid image, missing field).
- Burst 100 concurrent: 100/100 HTTP 200 di kedua backend.
