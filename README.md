# RoadGuard AI

A research-led, end-to-end road-damage detection and monitoring platform.

> **Status:** Phase 1 (data pipeline) complete on `dev`: the RDD2022 split (manifest SHA-256
> `27cd203f…`, train 25,155 / val 5,429 / test 5,400) replaced the earlier `6fbd41f` manifest
> before any training used it.
> The application stack (Phases 6–8: FastAPI + PostGIS backend, React dashboard, Docker
> Compose, CI) is built and smoke-tested locally. **No model has been trained and no metrics
> exist yet** (Phase 2), so the app currently stores and reviews images without running
> detection. The leakage-aware RDD2022 split is documented in
> [`docs/data_dictionary.md`](docs/data_dictionary.md). See
> [`docs/implementation_plan.md`](docs/implementation_plan.md) for the phased plan.

## Goals

1. A reproducible YOLO11 baseline on the public **RDD2022** dataset (four classes: D00 longitudinal
   crack, D10 transverse crack, D20 alligator crack, D40 pothole).
2. Measured generalisation to a separately collected local road-image dataset.
3. Local fine-tuning, uncertainty/calibration and active-learning studies.
4. A FastAPI + PostGIS backend and React/Leaflet dashboard for human review of detections.

## Repository layout

```text
configs/            dataset, path and training configuration (YAML)
src/roadguard/      reusable, typed Python package (data, models, evaluation, common)
tests/              pytest suite (synthetic fixtures; no real dataset images in Git)
app/backend/        FastAPI + SQLAlchemy/GeoAlchemy2 API, Alembic migrations, its own tests
app/frontend/       React + TypeScript + Leaflet review dashboard (Vite, Vitest)
docker-compose.yml  local application stack: PostGIS, migrate, api, frontend
notebooks/          thin Colab notebooks that call src/ functions
data_splits/        committed split manifests (CSV, image IDs only)
reports/            generated audit and experiment reports
docs/               plan, architecture, data dictionary, workflows
```

Datasets, images, model weights, MLflow stores and `.env` files are **never** committed.

## Local setup (development / CPU)

```bash
py -3.13 -m venv .venv            # Windows; use python3.13 -m venv .venv elsewhere
.venv/Scripts/activate            # Windows; source .venv/bin/activate elsewhere
pip install -r requirements-lock.txt
pip install -e . --no-deps
pytest
```

Full-dataset auditing and GPU training run on Google Colab — see [`docs/colab_workflow.md`](docs/colab_workflow.md).

## Running the application

```bash
cp .env.example .env              # set POSTGRES_PASSWORD
docker compose up --build -d
docker compose ps                 # db, api, frontend healthy; migrate exited 0
```

Dashboard: <http://127.0.0.1:8080>. API docs: <http://127.0.0.1:8000/docs>. Model set-up,
backup/restore, security limits and upgrades are covered in
[`docs/deployment.md`](docs/deployment.md). The API is described in
[`docs/api.md`](docs/api.md) and the design in [`docs/architecture.md`](docs/architecture.md).

Detections are model suggestions until a person reviews them. The dashboard is not an
engineering assessment of road condition or severity, and it is not hardened for public
exposure (no HTTPS, user accounts or rate limiting yet).

Developing the app outside Docker:

```bash
# backend (needs a PostGIS database; tests create and drop their own)
cd app/backend && pip install --no-deps -r requirements-dev.lock
docker run -d --name roadguard-testdb -e POSTGRES_USER=test -e POSTGRES_PASSWORD=test \
  -e POSTGRES_DB=roadguard_test -p 55432:5432 postgis/postgis:17-3.5
ROADGUARD_REQUIRE_TEST_DB=1 pytest
# frontend (proxies /api to http://localhost:8000)
cd app/frontend && npm ci && npm run dev
```

## Data

RDD2022 is obtained only from its official figshare record
(DOI [10.6084/m9.figshare.21431547.v1](https://doi.org/10.6084/m9.figshare.21431547.v1)).
The figshare record does not state a dataset licence; until terms are confirmed, no RDD2022
imagery is redistributed in this repository. The official RDD2022 test folders are **unlabelled**,
so validation and test splits are carved from the labelled training folders using leakage-aware
grouping. Results are therefore **not directly comparable** to CRDDC'2022 leaderboard scores.

## Licensing note

Training and inference use [Ultralytics](https://github.com/ultralytics/ultralytics), which is
licensed under AGPL-3.0. This affects how a network-served application built on it may be distributed.
A project licence has not yet been chosen.
