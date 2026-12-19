# Architecture

RoadGuard AI has two halves that share only artifacts: an **offline ML pipeline** (data
preparation, training, evaluation) and an **online application** (inference, storage, human
review). The application never trains. The pipeline never writes to the application database.

```text
 Offline (Colab GPU / local CPU)                       Online (docker compose, local)
 ───────────────────────────────                      ────────────────────────────────────────────
 RDD2022 zip ──► src/roadguard/data                   Browser ──► frontend (nginx :8080)
   audit, hashes, embeddings,                                     │ static React build
   verified near-duplicate groups,                                │ /api/* proxied
   leakage-safe split manifests                                   ▼
        │                                              api (FastAPI :8000, uvicorn)
        ▼                                                ├─ storage: validated uploads,
 YOLO11 training + evaluation (Phase 2)                  │   content-addressed volume
   MLflow runs, checkpoints,                             ├─ detector registry: Ultralytics YOLO
   evaluation_summary.json                               │   (optional; 503 when absent)
        │                                                └─ SQLAlchemy + GeoAlchemy2
        └──── weights + summary ─► artifacts/models ─►       ▼
              (mounted read-only at /models)           db (PostgreSQL 17 + PostGIS 3.5)
                                                         migrations: Alembic (one-shot job)
```

## Backend (`app/backend`)

| Module | Responsibility |
|---|---|
| `app/config.py` | Typed settings from `ROADGUARD_*` env vars; validated at start-up |
| `app/db.py` | Engine, session factory, request-scoped session dependency |
| `app/models.py` | ORM tables and check constraints (below) |
| `app/storage.py` | Upload size limit, Pillow-based image validation, atomic content-addressed storage, path-escape protection |
| `app/detector.py` | `Detector` protocol, `UltralyticsDetector`, `DetectorRegistry` (loads once, reports why it can't) |
| `app/services.py` | Business logic: inference, reviews, filters, serialisation. Route handlers stay thin |
| `app/routers/*` | HTTP layer: health, surveys, images, detections (and map), stats |
| `app/main.py` | App factory, JSON logging, request-id middleware, error mapping |
| `migrations/` | Alembic: PostGIS extension, tables, indexes, constraints |

Model loading is separate from the routes. A missing or broken model artifact leaves the
API running, readiness reports the reason, and inference returns 503. Tests swap in a fake
detector through the same registry.

### Data model

```text
surveys 1──* images 1──0..1 locations (geom POINT, SRID 4326, GiST index,
   │            │                        accuracy_m, source: gps|exif|manual|unknown)
   │            └─1──* detections *──1 model_versions (name, artifact uri, sha256,
   │                       │                          class names, provenance)
   │                       └─1──* review_events (decision, new class, note, reviewer, time)
```

- `detections.review_status` is `pending` until a person decides. Then it becomes
  `accepted`, `rejected`, `reclassified` (with `reviewed_class_name`) or `flagged`. Only
  accepted and reclassified detections count as **confirmed reports**.
- `review_events` keeps every decision, so the history of a detection can be audited.
- Each image has one location. Each detection gets its position through its image, so
  location fields are not duplicated. The location is where the image was taken, which is
  approximate. It is not where the damage is.
- `confidence` is the raw detector score, stored with the model version that produced it.

### Not in scope yet

- Repeated-survey association (new, persistent, potentially repaired). It needs comparable
  surveys of the same route, which don't exist yet. When added, the statuses must stay
  conservative (see CLAUDE.md §10).
- A maintenance-priority score. No documented heuristic exists, and box size is not severity.
- Calibrated probabilities and uncertainty-based routing (Phase 5).

## Frontend (`app/frontend`)

Vite, React 19 and TypeScript (strict), with react-router and Leaflet. `src/api/` holds the
typed client and response types that mirror the backend schemas. Every page has explicit
loading, error (with retry) and empty states.

| Screen | Route | Notes |
|---|---|---|
| Overview | `/` | Model detections and confirmed reports counted separately |
| Review queue | `/review` | Unreviewed or flagged, least confident first; accept, reject, reclassify, flag |
| Detections | `/detections` | Filters (status, class, score, survey), pagination |
| Detection detail | `/detections/:id` | Source image with boxes, location provenance, review history, review form |
| Map | `/map` | GeoJSON for the visible bounds; popups show location source and accuracy |
| Surveys | `/surveys`, `/surveys/:id` | Create, list, summary, images |
| Upload | `/upload` | Image, survey, location and source; detection disabled when no model is loaded |
| Model | `/model` | Active model and saved evaluation artifact only; no live accuracy |

## Deployment and CI

See [deployment.md](deployment.md). CI (`.github/workflows/ci.yml`) runs four jobs:

- the ML package: ruff, mypy, pytest;
- the backend: ruff, mypy, and pytest against a disposable PostGIS service container;
- the frontend: typecheck, lint, Vitest, build;
- `docker compose config` validation.
