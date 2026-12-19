# Deployment (local Docker Compose)

The application stack runs PostGIS, a one-shot migration job, the FastAPI service and the
React dashboard (nginx). Training is **not** part of this stack: it runs in Colab (see
[colab_workflow.md](colab_workflow.md)). This guide covers a **local, single-machine**
deployment. Nothing here is a public deployment. See the security section before exposing
the stack beyond `127.0.0.1`.

## Services

| Service | Image | Role | Host port |
|---|---|---|---|
| `db` | `postgis/postgis:17-3.5` | PostgreSQL 17 + PostGIS 3.5; named volume `db-data` | none |
| `migrate` | `roadguard-api:local` | Runs `alembic upgrade head` once, then exits 0 | none |
| `api` | `roadguard-api:local` | FastAPI (uvicorn), non-root uid 10001, read-only root filesystem | `127.0.0.1:8000` |
| `frontend` | `roadguard-dashboard:local` | Static build on unprivileged nginx; proxies `/api` to `api` | `127.0.0.1:8080` |

Start-up order is enforced with health checks: `db` healthy → `migrate` completed → `api`
healthy → `frontend`. Each service has a CPU and memory limit (`deploy.resources.limits`):
db 1 CPU / 1 GB, api 2 CPU / 2 GB, frontend 0.5 CPU / 256 MB. Raise the api memory limit if
you enable inference (`INSTALL_INFERENCE=true`), since PyTorch on CPU needs more.

## Clean-clone walkthrough

So far this has been run on the development machine (with cached base images), not on a
fresh machine.

Prerequisites: Git, and Docker with Compose v2 (`docker compose version`).

```bash
git clone https://github.com/hamzaN1/roadguard-ai.git
cd roadguard-ai
cp .env.example .env
# Edit .env: set POSTGRES_PASSWORD to a long random value (no @ : / characters).
docker compose config --quiet          # validates the file and the required variables
docker compose up --build -d
docker compose ps                      # db, api, frontend "healthy"; migrate exited (0)
curl http://127.0.0.1:8000/api/v1/ready
```

Open the dashboard at <http://127.0.0.1:8080>. Until a model is configured, `/ready` reports
`"model": {"loaded": false, ...}`. You can still upload images with detection turned off,
create surveys and browse; inference endpoints return 503.

Useful commands:

```bash
docker compose logs -f api                       # structured JSON request logs
docker compose run --rm migrate                  # re-apply migrations (idempotent)
docker compose exec api alembic current          # current migration revision
docker compose down                              # stop; keeps the db-data and uploads volumes
```

**Never run `docker compose down -v`** unless you mean to delete the database and every
uploaded image.

## Adding a trained model

The model comes from Phase 2 (YOLO11 trained on RDD2022 in Colab). No checkpoint exists
yet, so no real inference has been run through this stack.

1. Put the weights in `artifacts/models/` (git-ignored). The folder is mounted read-only at
   `/models`.
2. In `.env`, set:
   ```
   INSTALL_INFERENCE=true
   ROADGUARD_MODEL_PATH=/models/<weights>.pt
   ROADGUARD_MODEL_NAME=<run name, e.g. yolo11n-rdd2022-v1>
   ROADGUARD_EVALUATION_SUMMARY_PATH=/models/evaluation_summary.json   # optional, saved artifact
   ```
3. `docker compose up --build -d`. The api image now includes CPU PyTorch and Ultralytics
   (about 1 GB more).
4. Check that `curl http://127.0.0.1:8000/api/v1/models` shows `"loaded": true` and the
   weights' SHA-256.

If the path is wrong or Ultralytics is missing, the API still starts and reports why in
`/ready` and `/models`. Inference answers 503 rather than failing silently.

## Configuration

All settings come from environment variables (`.env`, read by Compose). The API validates
them at start-up and refuses to start on bad values: a non-PostgreSQL URL, an empty class
list, or production without an API key.

| Variable | Default | Notes |
|---|---|---|
| `POSTGRES_PASSWORD` | *required* | Compose stops with an error if unset |
| `POSTGRES_DB` / `POSTGRES_USER` | `roadguard` | |
| `ROADGUARD_ENVIRONMENT` | `development` | `production` requires `ROADGUARD_API_KEY` |
| `ROADGUARD_API_KEY` | empty | When set, all writes need `X-API-Key` |
| `ROADGUARD_MAX_UPLOAD_MB` | 15 | nginx allows 20 MB bodies; keep the API limit below that |
| `ROADGUARD_MAX_IMAGE_SIDE` | 10000 | Not in `.env.example`; add it to the `api` environment if needed |
| `ROADGUARD_MODEL_PATH` | empty | Empty = no model |
| `ROADGUARD_MODEL_CONF` / `ROADGUARD_MODEL_IMGSZ` | 0.25 / 640 | Inference settings |
| `ROADGUARD_CLASS_NAMES` | `D00,D10,D20,D40` | Must match the model's classes |
| `ROADGUARD_CORS_ORIGINS` | empty | Comma-separated. Not needed when the dashboard is served by nginx |
| `INSTALL_INFERENCE` | `false` | Build argument for the api image |
| `MODEL_DIR` | `./artifacts/models` | Host folder mounted at `/models` |
| `WEB_PORT` / `API_PORT` | 8080 / 8000 | Bound to 127.0.0.1 only |

Secrets live in `.env`, which is git-ignored. `.env.example` holds safe placeholder values only.

## Backup and restore

Tested against this stack (December 2026): the database dump, the restore into a scratch
database (row counts, SRID 4326 and Alembic revision preserved), and the uploads archive.
The two **in-place** restores (`--clean` over the live database, and extracting the uploads
archive) are written but have not been run. Rehearse them on a copy before relying on them.

**Database**

```bash
# Backup (custom format, compressed)
docker compose exec -T db sh -c 'pg_dump -U "$POSTGRES_USER" -d "$POSTGRES_DB" -Fc' > roadguard_$(date +%F).dump

# Check a backup by restoring it into a scratch database
docker compose exec -T db sh -c 'createdb -U "$POSTGRES_USER" restore_check && pg_restore -U "$POSTGRES_USER" -d restore_check --no-owner' < roadguard_YYYY-MM-DD.dump
docker compose exec -T db sh -c 'dropdb -U "$POSTGRES_USER" restore_check'

# Restore over the live database (destructive: stop the api first)
docker compose stop api frontend
docker compose exec -T db sh -c 'pg_restore -U "$POSTGRES_USER" -d "$POSTGRES_DB" --clean --if-exists --no-owner' < roadguard_YYYY-MM-DD.dump
docker compose up -d
```

**Uploaded images** (volume `uploads`; Git Bash on Windows needs `MSYS_NO_PATHCONV=1`):

```bash
docker compose exec -T api tar -C /data -cf - uploads > uploads_$(date +%F).tar
# restore: the api filesystem is read-only except /data/uploads
docker compose exec -T api tar -C /data -xf - < uploads_YYYY-MM-DD.tar
```

Back up the database and the uploads together. Detections point to image files by their
content hash.

## Security before any public exposure

The default stack suits a single trusted machine. It binds only to `127.0.0.1`. Before
exposing it to a network, the following must be addressed. **None of it is implemented yet:**

- **HTTPS**: put a TLS-terminating reverse proxy (Caddy, Traefik, or nginx with certificates)
  in front of `frontend`. Never send the API key over plain HTTP.
- **Authentication and authorisation**: the single shared `X-API-Key` protects writes only.
  Reads are open, including images and locations. A real deployment needs per-user accounts,
  roles (reviewer vs viewer), and audit identity taken from the login rather than the
  free-text `reviewer` field.
- **Privacy**: uploaded road images can contain faces, licence plates and precise locations.
  Blur or redact them before public demos, and restrict read access.
- **Rate limiting**: none in the API. Add it at the proxy (e.g. nginx `limit_req`) for
  uploads and inference in particular.
- **CORS**: off by default. The dashboard uses the same origin through nginx. Only set
  `ROADGUARD_CORS_ORIGINS` to specific trusted origins.
- **Set `ROADGUARD_ENVIRONMENT=production`**: start-up then fails without an API key.
- The nginx config sends `X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy` and a
  Content-Security-Policy. The CSP allows map tiles from `tile.openstreetmap.org`. Public use
  of OSM tiles must follow the OSM tile usage policy; consider your own tile source.

## Upgrading dependencies

Versions are pinned: Docker base images by tag (`python:3.13-slim`, `node:24-alpine`,
`nginxinc/nginx-unprivileged:1.29-alpine`, `postgis/postgis:17-3.5`), Python by lock file,
and the frontend by `package-lock.json`.

**Backend locks** (`app/backend/requirements.lock`, `requirements-dev.lock`): edit the
matching `.in` file, then regenerate the lock on Linux / Python 3.13 so it matches the image
and CI. From `app/backend`:

```bash
docker run --rm -v "$PWD:/w" -w /w python:3.13-slim sh -c \
  'pip install -q --root-user-action=ignore -r requirements.in >/dev/null && pip freeze' \
  | python -c "import sys; print(''.join(sorted(sys.stdin, key=lambda l: l.split('==')[0].lower())).lower(), end='')" \
  > requirements.lock.new
# Add the "# Generated from ..." header line, review the diff, then replace requirements.lock.
# Repeat with requirements-dev.in -> requirements-dev.lock.
```

The Docker build runs `pip install --no-deps -r requirements.lock && pip check`, so a lock
that is missing a dependency fails the build.

**Frontend**: run `npm outdated`, then `npm install <pkg>@<version>` in `app/frontend`, and
commit the `package-lock.json` change.

**PostGIS major upgrade**: a new PostgreSQL major version cannot open the old data
directory. Dump with the old image, start the new image on a fresh volume, then restore.

After any upgrade, run the checks CI runs (backend `ruff`/`mypy`/`pytest` against a disposable
PostGIS; frontend `typecheck`/`lint`/`test`/`build`) and `docker compose up --build` with the
smoke test below.

## Smoke test

These checks were run against this stack (December 2026). A detection was inserted by hand
in SQL, because no trained model exists yet:

1. `docker compose ps`: db, api and frontend healthy; migrate exited 0.
2. `GET /healthz` (nginx) returns `ok`. SPA routes (`/`, `/review`, `/detections/1`, `/map`,
   `/model`) return 200.
3. `GET /api/v1/ready` reports database ok and model not configured.
4. `POST /api/v1/surveys` → 201. A multipart upload with lat/lon/accuracy → 201, with the
   location stored as SRID 4326. `GET /images/1/file` → 200 `image/jpeg`.
5. A non-image upload → 415. Reclassify without a class → 422. Unknown class → 422.
6. Detection → `GET /map/detections` inside the bbox returns it with `location_source` and
   accuracy; outside the bbox returns nothing.
7. Review `reclassify → D20` → 201. The overview moves it from unreviewed to confirmed.
8. `pg_dump` → `pg_restore` into a scratch database preserves the data.

The UI itself was checked through these API calls via nginx plus the frontend component
tests. It has not been clicked through in a browser. The smoke-test rows were deleted
afterwards.

The automated version of the inference-to-review workflow, with a fake detector, is in
`app/backend/tests/test_api.py`. It runs in CI against a disposable PostGIS database.
