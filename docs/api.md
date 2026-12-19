# RoadGuard AI API (v1)

FastAPI service in `app/backend`. All routes live under `/api/v1`. Interactive OpenAPI docs
are at `/docs` on the API port (default `http://127.0.0.1:8000/docs`). The dashboard reaches the
API through nginx at `/api`.

## Conventions

- **JSON** responses. Errors have the form `{"detail": ...}`: a string, or a list of field
  errors for 422.
- **Writes** (`POST`) need the `X-API-Key` header when `ROADGUARD_API_KEY` is set. With no key
  configured (local development only), writes are open. Reads are always open; see
  [deployment](deployment.md#security-before-any-public-exposure).
- **Pagination**: `limit` (max 200, default 50) and `offset`. Responses look like
  `{items, total, limit, offset}`.
- **Coordinates** are WGS 84 (EPSG:4326, `srid` 4326), stored as PostGIS `POINT` with a GiST
  index. Each location records its `source` (`gps` | `exif` | `manual` | `unknown`) and an
  optional `accuracy_m`. A location says where the **image** was taken, approximately. It is
  not the exact position of the damage.
- **Confidence** is the raw detector score. It is not a calibrated probability.
- Every response has an `X-Request-ID` header (taken from the request if one was sent). The
  same id appears in the structured JSON logs.

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Liveness (process is up) |
| GET | `/ready` | Readiness: database reachable (503 if not), plus model status |
| POST | `/surveys` | Create a survey `{name, route_id?, captured_at?, device?, notes?}` |
| GET | `/surveys` | List surveys |
| GET | `/surveys/{id}` | Survey summary: image/detection counts by status and class |
| POST | `/images?infer=true` | Upload one image (multipart; see below) |
| GET | `/images?survey_id=` | List images |
| GET | `/images/{id}` | Image metadata and location |
| GET | `/images/{id}/file` | The stored image bytes |
| POST | `/images/{id}/inference` | Run the configured model on a stored image |
| GET | `/detections` | List with filters (below) |
| GET | `/detections/{id}` | Detection, its image and its review history |
| POST | `/detections/{id}/reviews` | Record a human review decision |
| GET | `/map/detections?bbox=` | GeoJSON FeatureCollection of located detections |
| GET | `/stats/overview` | Counts that keep model detections and confirmed reports apart |
| GET | `/models` | Active model, model versions, saved evaluation summary |

### Upload: `POST /images`

Multipart form fields:

- `file` (required): JPEG or PNG. Limit `ROADGUARD_MAX_UPLOAD_MB` (default 15); larger is
  rejected with 413. The image is decoded with Pillow, so a file whose content is not a JPEG or
  PNG gets 415. Sides above `ROADGUARD_MAX_IMAGE_SIDE` get 422.
- `survey_id`, `captured_at` (ISO 8601).
- `latitude`, `longitude`: give both or neither, each range-checked. `accuracy_m` ≥ 0.
  `location_source`.

Files are stored by their SHA-256 (`uploads/ab/abcd….jpg`); a repeat upload reuses the same
file. With `infer=true` and no model loaded the call answers **503**. Use `infer=false` to
store images before a model exists. The response is `{image, detections, inference}`, where
`inference` is `completed` or `skipped`.

Running inference on an image the same model version has already processed returns 409.
Inference errors mark the image `failed` and record the error.

### Detection filters: `GET /detections`

`status` (pending | accepted | rejected | reclassified | flagged), `class_name` (matches the
reviewed class when there is one), `survey_id`, `image_id`, `min_confidence`,
`max_confidence`, `bbox` (`min_lon,min_lat,max_lon,max_lat`), `captured_from`,
`captured_to`, and `sort` (`-created_at` is the default; `confidence` puts the least
confident first, for the review queue).

### Review: `POST /detections/{id}/reviews`

```json
{"decision": "accept | reject | reclassify | flag", "new_class_name": "D20",
 "note": "optional", "reviewer": "optional"}
```

`reclassify` needs `new_class_name` from `ROADGUARD_CLASS_NAMES`; anything else gets 422.
Each decision is kept as a `review_events` row, and the detection's `review_status` becomes
accepted, rejected, reclassified or flagged. Only **accepted** and **reclassified** count as
confirmed reports.

### Map: `GET /map/detections`

`bbox` is required. Optional: `status`, `class_name`, `survey_id`, and `limit` (default 2000,
max 5000). Each feature's properties include `location_source` and `location_accuracy_m`.
`truncated: true` means more detections exist than were returned; zoom in to see them.

### Models: `GET /models`

`active` holds `loaded`, plus `error` when no model is loaded. `versions` lists the model
versions that produced detections. `evaluation` is read only from the JSON file named in
`ROADGUARD_EVALUATION_SUMMARY_PATH`, which is a saved evaluation artifact. The API never
computes or estimates live accuracy.

## Status codes

| Code | When |
|---|---|
| 401 | Missing or wrong `X-API-Key` on a write, when a key is configured |
| 404 | Unknown survey, image or detection |
| 409 | Already processed by this model version; integrity conflict |
| 413 | Upload too large |
| 415 | Not a JPEG/PNG image |
| 422 | Validation error (fields, coordinates, class name, image size) |
| 503 | Model not loaded (inference) or database unavailable |
