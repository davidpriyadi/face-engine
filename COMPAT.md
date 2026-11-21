# Kompatibilitas dengan InsightFace

Dua hal berbeda yang sering dicampur, jadi dipisah:

1. **Pipeline model** (SCRFD detect + ArcFace embed + liveness) → harus identik.
2. **Lapisan REST** (`/v1/detect` dst.) → sengaja dipotong, tapi wire format diikuti.

## 1. Pipeline model: identik, terukur

Dibandingkan langsung dengan `insightface` master
(`python-package/insightface/model_zoo/scrfd.py`, varian multi-size) + `arcface_onnx.py`,
di 4 gambar (1 dan banyak wajah), input size `(96,96)+(512,512)`, threshold 0.5 / NMS 0.4:

| Metrik | Selisih maksimum |
|---|---|
| bbox | 0.0000 px |
| 5 landmark | 0.0000 px |
| detection_score | 0.000000 |
| cosine embedding | 1.00000000 |
| liveness `live_score` (buffalo addon, 40 wajah) | 0.00e+00 |

Artinya sama persis, bukan "mirip". Yang dipakai sama:
- `SCRFD.forward` → `cv2.dnn.blobFromImage`, mean 127.5 / std 128, swapRB
- anchor center cache + `distance2bbox` / `distance2kps`
- `nms()` milik SCRFD, satu pass NMS global setelah semua resolusi digabung
- `face_align.norm_crop(..., image_size=112)` lalu `ArcFaceONNX.get_feat`
- L2-normalize embedding, cosine = dot product

Kenapa loop per-size manual, bukan satu `detect(input_size=[...])`?
Karena `insightface==0.7.3` (yang di-pin di `requirements.txt`) `SCRFD.detect` hanya
menerima satu ukuran; varian multi-size baru ada di master. Loop manual menghasilkan
output identik (terbukti di tabel di atas) dan tetap jalan di 0.7.3 maupun master.

## 2. Lapisan REST: mengikuti `insightface_server`, dengan pemotongan

Wire format diambil dari `server/backend/insightface_server`:

| Elemen | Status |
|---|---|
| `bbox.pixels{x,y,width,height}` + `bbox.normalized{left,top,width,height}` | sama |
| `landmarks` 5 titik, dibulatkan 3 desimal | sama |
| Rute + layout paket (`api/`, `inference/`, `services/`) | mengikuti upstream; hanya modul yang dipakai |
| `detection_score` | sama |
| `quality{score,sharpness,brightness,pose}` | sama (formula `quality.py` upstream) |
| `request_id` di setiap response | sama |
| error envelope `{error:{code,message,details},request_id}` | sama |
| `processing_ms` | sama |
| `/v1/embeddings` → `faces[]` berisi `embedding` + `model` | sama |
| `/v1/compare` → `matched,similarity,threshold,source_face,target_face` | sama |
| auth Bearer opsional | disederhanakan: satu `API_KEY`, bukan tabel API key di DB |
| limit byte/pixel gambar, EXIF transpose, format JPEG/PNG/WebP/BMP | sama |
| batas `max_faces` (≤100) + cap `MAX_DETECTED_FACES` | sama |
| timeout request → `503 request_timeout` | sama |

Klien yang sudah jalan melawan upstream tetap jalan, **kecuali** yang memakai field di bawah.

## Yang sengaja beda

| Beda | Upstream | Di sini | Alasan |
|---|---|---|---|
| `collection_id` form field | ada (profil deteksi per collection) | tidak ada | tanpa collections; profil dari env |
| `min_score`, `face_selection` | ditolak `400 request_detection_override_not_supported` | diabaikan (FastAPI buang field tak dikenal) | bukan parameter yang didukung; kirim tidak akan error |
| liveness di response | ada kalau addon aktif | ada kalau `LIVENESS=on` | port langsung `insightface.addons.liveness`, skor identik (`live_score` diff 0, 40 wajah) |
| `/v1/detect` response | `faces`, `processing_ms` | `+ image{width,height,sha256}` | tambahan additive, tidak merusak klien |
| `/v1/embeddings` `model` | manifest + license lengkap | `models_dir`, file, provider, dim, threshold, concurrency | tanpa manifest/licensing |
| Batas ukuran request | global `max_request_bytes` dicek sebelum parsing | per-file `MAX_IMAGE_BYTES` (compare = 2 file) | tanpa buffering body di memori |
| Header keamanan | CSP, Permissions-Policy, X-Frame-Options DENY | hanya `X-Content-Type-Options` | CSP upstream mematikan Swagger UI bawaan; service ini API + `/docs` |
| Health | cek SQLite `quick_check` | flag ready proses | tanpa DB |
| Endpoint lain | collections, persons, search, monitors, addons | tidak ada | YAGNI |

## Cara cek ulang

```bash
# 1) identik dengan model_zoo + liveness (agreement harus 1.000000)
python test_engine.py

# paritas liveness vs adapter upstream asli (butuh checkout insightface master)
INSIGHTFACE_SRC=/path/to/insightface/python-package python test_engine.py

# 2) kontrak REST
python test_api.py
```

Skrip pembanding langsung ke source insightface master (bukan bagian repo, sekali pakai):
bandingkan `SCRFD.detect` + `ArcFaceONNX.get_feat` multi-size vs `Engine.analyze`;
selisih bbox/landmark/score harus 0 dan cosine 1.0.
