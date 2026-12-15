# RoadGuard AI — Claude Engineering & Deployment Instructions

> **Purpose:** This file is the project-level operating guide for Claude Code (or another Claude coding agent). It defines the implementation sequence, architecture, engineering rules, deployment requirements, and acceptance gates for RoadGuard AI.
>
> **Project status at authoring:** Planning/blueprint exists. Do not assume that a repository, dataset, trained model, API, frontend, database, tests, or deployment already exists. Inspect the actual workspace and report what is present before changing anything.

---

## 1. Mission

Build **RoadGuard AI**, a research-led, end-to-end road-damage detection and monitoring platform.

The system should:

1. Detect road damage in images using a PyTorch/YOLO object detector.
2. Establish a reproducible public-data baseline using RDD2022.
3. Measure generalization to a separately collected local road-image dataset.
4. Evaluate local fine-tuning and, later, uncertainty/calibration and active-learning approaches.
5. Store reviewed detections and geospatial metadata.
6. Provide an API and web dashboard for reviewing detections and monitoring surveyed routes.
7. Be testable, documented, and deployable using Docker Compose.

The project is both a **computer-vision portfolio project** and a **working software product**. Research validity and engineering reliability take precedence over feature count.

## 2. Non-negotiable operating rules

### 2.1 Inspect before implementing

At the beginning of every session:

- Inspect the repository tree, Git status, current branch, recent commits, README, dependency files, tests, configuration, and existing implementation.
- Identify what is implemented, partially implemented, missing, broken, or unverified.
- Do not overwrite working code or replace architecture without explaining why.
- Do not claim a feature is complete unless its acceptance criteria have been tested.
- Do not invent dataset counts, model metrics, commits, test results, or deployment status.

### 2.2 Plan, then execute in small increments

Before a phase begins:

1. Summarize the current state.
2. List the files to create or modify.
3. Describe the implementation approach and key decisions.
4. Identify risks and dependencies.
5. State test commands and measurable acceptance criteria.

Then implement the smallest useful vertical slice. Run tests and report the actual results. Ask for approval before destructive operations, paid cloud services, public deployment, credential changes, or actions that could expose private data.

Do not ask for approval for every harmless file edit. Use sound engineering judgment within the approved phase.

### 2.3 Preserve research integrity

- Treat all proposed dataset sizes, performance values, and research outcomes as targets or hypotheses until measured.
- Keep the final test set out of training, checkpoint selection, threshold tuning, and iterative model decisions.
- Use route-, area-, survey-, or source-grouped splits where metadata allows. Do not randomly split adjacent video frames or near-duplicate images across partitions.
- Inspect exact and near duplicates across partitions.
- Record dataset provenance, licensing, class definitions, annotation transformations, split manifests, and random seeds.
- Report per-class performance and failure cases, not only aggregate metrics.
- Detector confidence is not automatically a calibrated probability.
- A missing detection in a later survey does not prove that damage was repaired.
- Bounding-box dimensions alone do not establish physical depth or engineering severity. Use “maintenance-priority score” only if a documented heuristic is implemented; do not present it as an engineering safety assessment.
- Protect faces, license plates, precise location data, and other sensitive information in collected data and public demos.

## 3. Intended technology stack

Use these technologies unless the existing repository contains a justified, compatible alternative:

| Layer | Technology | Responsibility |
|---|---|---|
| Training | Python, PyTorch, Ultralytics YOLO11 | Training and evaluation |
| Image processing | OpenCV | Image validation, preprocessing and visualization |
| Experiment tracking | MLflow | Parameters, metrics, artifacts and run lineage |
| API | FastAPI, Pydantic | Inference and application endpoints |
| Database | PostgreSQL + PostGIS | Damage reports, routes, surveys and geographic queries |
| Frontend | React + TypeScript | Dashboard and review workflow |
| Map | Leaflet | Damage locations and route visualization |
| Tests | Pytest, frontend test tooling | Unit, integration and smoke tests |
| Packaging | Docker, Docker Compose | Reproducible local deployment |
| CI | GitHub Actions | Automated quality gates |

Use Google Colab for GPU-heavy training when required. Use Google Drive or another explicitly configured artifact store for datasets, checkpoints and training outputs. Keep large datasets and model weights out of Git.

Do not add Kubernetes, microservices, message queues, cloud infrastructure, authentication vendors, or other infrastructure unless a demonstrated requirement justifies them.

## 4. Architecture and repository layout

Start with a modular monorepo. Adapt to the existing repository rather than blindly recreating it.

```text
RoadGuard-AI/
├── CLAUDE.md
├── README.md
├── .gitignore
├── .env.example
├── docker-compose.yml
├── configs/
│   ├── dataset.yaml
│   ├── baseline.yaml
│   └── finetune.yaml
├── notebooks/
│   ├── 01_dataset_audit.ipynb
│   ├── 02_prepare_data.ipynb
│   ├── 03_baseline_training.ipynb
│   ├── 04_baseline_evaluation.ipynb
│   ├── 05_local_finetuning.ipynb
│   ├── 06_uncertainty.ipynb
│   └── 07_active_learning.ipynb
├── src/
│   └── roadguard/
│       ├── data/
│       ├── models/
│       ├── evaluation/
│       └── common/
├── app/
│   ├── backend/
│   │   ├── app/
│   │   ├── migrations/
│   │   └── tests/
│   └── frontend/
├── tests/
├── reports/
│   ├── dataset_audit/
│   ├── experiments/
│   └── model_cards/
├── artifacts/                 # ignored by Git; local exports only
└── docs/
    ├── architecture.md
    ├── data_dictionary.md
    ├── api.md
    └── deployment.md
```

Keep modules small and typed. Avoid putting all business logic in notebooks or API route handlers. Notebooks should call reusable functions from `src/`.

## 5. Phased implementation plan and acceptance gates

### Phase 0 — Workspace reconnaissance and engineering plan

**Tasks**

- Inspect repository and Git state.
- Check Python, Node, Docker and Docker Compose availability.
- Identify available GPU/Colab constraints.
- Review current files and detect existing functionality.
- Create or update the implementation plan and architecture notes.
- Identify secrets, data files and large artifacts that must not enter Git.

**Acceptance gate**

- A concise state-of-project report exists.
- Proposed changes are scoped and ordered.
- No existing work was overwritten.
- Risks and prerequisites are explicit.

### Phase 1 — Repository, environment and RDD2022 audit

**Tasks**

- Establish a clean Python environment and pinned, compatible dependencies.
- Record Python, PyTorch, CUDA, Ultralytics and OpenCV versions.
- Add configuration-driven paths; never hardcode a developer-specific absolute path.
- Obtain RDD2022 only from an authorized source and follow its license/terms.
- Inspect image formats, annotation format, class definitions and source metadata.
- Validate corrupt/missing images, image-label pairing, class IDs and bounding boxes.
- Visualize a representative sample of annotations.
- Count images and instances per class and report empty-label images.
- Check exact and near duplicates.
- Create reproducible split manifests. Preserve official benchmark splits when required for comparability; use route/area/source grouping for local data when metadata permits.
- Add unit tests for parsing, conversion, class mapping, bounding-box validity and split isolation.

**Acceptance gate**

- Dataset audit report is generated from actual data.
- Class mapping is explicit and consistent.
- Converted labels pass validation.
- Split manifests are saved and reproducible.
- No known group or duplicate leakage remains unexplained.
- Tests pass.

### Phase 2 — YOLO11 baseline and evaluation

**Tasks**

- Start with YOLO11n; consider YOLO11s only if available compute supports it.
- Use a configuration file for model, image size, batch size, epochs, seed, paths and augmentation.
- Run a short smoke test before full training.
- Save checkpoints, logs, plots and run metadata to persistent storage.
- Track experiments in MLflow where configured.
- Evaluate on validation data during development.
- Use the held-out test split only for final evaluation after model selection.
- Report mAP@50, mAP@50:95, per-class AP, precision, recall, confusion matrix, and representative false positives/false negatives.
- Measure inference latency with device, batch size, image size, warm-up and timing method documented.
- Export a selected checkpoint for inference only after verifying parity or documenting export differences.

**Acceptance gate**

- A clean run can be reproduced from documented configuration.
- Checkpoint and run metadata are saved.
- Evaluation outputs are generated from the correct split.
- Failure cases and limitations are documented.
- No performance metric is reported without a saved source artifact.

### Phase 3 — Local dataset and domain-gap evaluation

**Tasks**

- Define a local collection protocol and obtain permission where needed.
- Capture route/survey/time/device metadata where feasible.
- Document missing or approximate GPS and timestamp information.
- Create an annotation guide for the chosen damage classes.
- Quality-check a second-reviewed subset and record disagreements.
- Split by route/area/survey or another defensible group key.
- Evaluate the public-data baseline on the local held-out set before local fine-tuning.
- Report the domain gap with class-wise results and confidence intervals where feasible.

**Acceptance gate**

- Local dataset provenance and annotation rules are documented.
- Grouped split and leakage checks pass.
- Baseline local-domain evaluation is saved.
- Small-sample limitations are explicit.

### Phase 4 — Local fine-tuning and domain adaptation

**Tasks**

- Compare the public-data baseline with local fine-tuning.
- Use controlled annotation budgets (for example, several documented fractions of the available training labels).
- Keep the local test set untouched until final comparison.
- Use identical evaluation settings and record all configuration differences.
- Compare augmentation or domain-adaptation approaches only after a fine-tuning baseline exists.
- Track class-wise changes and regressions.

**Acceptance gate**

- Results are comparable and reproducible.
- Improvements and regressions are both reported.
- No test-set-driven tuning occurred.

### Phase 5 — Uncertainty, calibration and active learning

**Tasks**

- Establish a clear baseline uncertainty method before adding complexity.
- Compare suitable approaches such as test-time augmentation or independently trained ensembles if compute permits.
- Evaluate calibration on held-out validation data; do not equate raw detector confidence with probability.
- Produce reliability/calibration plots and risk-coverage analysis where appropriate.
- Define a review-routing policy using validation-selected thresholds.
- Test out-of-distribution indicators cautiously and document their limitations.
- For active learning, rank candidate images for annotation and compare annotation efficiency against a documented random-selection baseline.

**Acceptance gate**

- Uncertainty and calibration are quantitatively evaluated.
- Review thresholds are selected without test leakage.
- Human review is represented as a workflow, not an unsupported claim of model certainty.

### Phase 6 — FastAPI and PostgreSQL/PostGIS backend

Build only after the model can be loaded and inference is reproducible.

**Initial entities**

- `surveys`: survey ID, route ID, capture time, device/camera metadata.
- `images`: image reference, survey reference, dimensions, capture metadata and processing state.
- `detections`: image reference, class, confidence, bounding box, model version and review status.
- `locations`: geographic point or supported geometry, coordinate reference system and location accuracy/quality metadata.
- `review_events`: reviewer decision, timestamp and optional note.
- `model_versions`: model identifier, artifact reference and provenance.

Avoid duplicating location fields without a clear data model. Store coordinates with an explicit SRID and validate them. Do not assume GPS is exact.

**Initial API capabilities**

- Health/readiness endpoint.
- Submit image or image reference for inference.
- Retrieve detections with pagination and filters.
- Retrieve a detection by ID.
- Update human-review status.
- Query detections by geographic bounds and date/survey.
- Retrieve route/survey summaries.

**Requirements**

- Pydantic request/response schemas.
- Database migrations.
- Input validation, upload limits and safe file handling.
- Structured logging and useful error responses.
- No secrets in source control.
- API integration tests using a disposable test database.
- Model loading should be isolated from route logic and should fail clearly if the configured artifact is missing.

**Acceptance gate**

- API starts from documented commands.
- Database migrations apply cleanly.
- Tests cover success, validation errors, missing model and database failure.
- Geographic queries use the intended SRID and indexes.

### Phase 7 — React dashboard and map

**Initial screens**

- Overview: counts and recent activity, clearly distinguishing detections from human-confirmed reports.
- Detection explorer: image, boxes, class, confidence and filters.
- Review queue: accept, reject, reclassify or flag for further review.
- Map: geospatial detections and route/survey filters.
- Survey detail: images, detections and metadata.
- Model/evaluation page: show version and measured evaluation summaries, not invented live accuracy.

**Requirements**

- Typed API client and explicit loading/error/empty states.
- Accessible controls and responsive layout.
- Map popups show the provenance and uncertainty of location.
- Avoid implying a detection is a confirmed road defect before review.
- Frontend tests for critical workflows.

**Acceptance gate**

- A user can inspect a detection, see its source image and location, and record a review decision.
- API and frontend work together in a local environment.
- No placeholder data is presented as real production data.

### Phase 8 — Docker, deployment, testing and documentation

**Local deployment target**

Use Docker Compose for the API, PostgreSQL/PostGIS and frontend. Add MLflow only if its tracking server and artifact storage are configured and tested. Do not put the training workload in the default application Compose stack.

**Deployment requirements**

- Multi-stage or otherwise lean Dockerfiles where appropriate.
- Non-root containers where practical.
- Health checks and service readiness.
- Persistent database volume.
- Explicit migration step.
- `.env.example` with variable names and safe example values only.
- Secrets supplied through environment or secret management; never committed.
- Upload and artifact directories mounted deliberately.
- Resource limits and file-size limits documented.
- Database backups and restore procedure documented for any persistent deployment.
- HTTPS, authentication, authorization, CORS and rate limiting addressed before public exposure.
- Pin image/dependency versions and document upgrade procedure.
- CI runs formatting/linting, type checks, unit tests and relevant integration tests.
- A clean-machine deployment walkthrough is tested.

**Suggested local commands** (adapt to actual filenames and scripts):

```bash
# Inspect configuration before starting
docker compose config

# Build and start services
docker compose up --build -d

# Inspect service status and logs
docker compose ps
docker compose logs -f api

# Run database migrations (use the actual project command)
docker compose exec api <migration-command>

# Run tests (use the actual project command)
docker compose exec api pytest

# Stop services; preserve named volumes
docker compose down
```

Do not use `docker compose down -v` unless the user explicitly intends to delete persistent database data.

**Acceptance gate**

- A clean clone can be configured using documented steps.
- Compose configuration validates.
- Services become healthy.
- Migrations and tests pass.
- A sample inference-to-review workflow works.
- Backup/restore and security limitations are documented.
- Public deployment is not claimed unless an actual deployment URL and smoke-test evidence exist.

## 6. Configuration and secrets

- Provide `.env.example`; never commit `.env`.
- Validate required environment variables at startup.
- Use separate development/test/production configuration.
- Keep data paths configurable.
- Keep model artifact paths configurable.
- Do not embed credentials, API keys, private URLs or personal data in notebooks, logs, screenshots or commits.
- Ignore datasets, raw images, model weights, MLflow local stores, caches, virtual environments, build output and secrets unless the repository intentionally uses Git LFS with explicit approval.

## 7. Quality gates and definition of done

A task is done only when:

1. Implementation exists in the repository.
2. Tests appropriate to the change exist and pass.
3. Linting/type checks pass where configured.
4. Error cases are handled.
5. Configuration and secrets are safe.
6. Documentation is updated.
7. The result is reproducible from stated commands.
8. Actual output is reported with evidence.

For ML changes, also require dataset/split provenance, experiment configuration, saved artifacts and evaluation on the correct split.

For deployment changes, also require a clean startup, health checks, migrations, logs and a working smoke test.

## 8. Claude session reporting format

At the end of each work session, provide:

- **Inspected:** files, services, repository state and artifacts examined.
- **Implemented:** exact files changed and behavior added.
- **Commands run:** exact commands.
- **Tests:** passed/failed/not run, with actual output summaries.
- **Artifacts:** checkpoints, reports, migrations or screenshots created, with paths.
- **Risks/blockers:** unresolved issues and why they matter.
- **Next step:** one recommended next task.
- **Git:** branch and commit hash if a commit was made; never claim a commit otherwise.

Do not mark a phase complete if its acceptance gate has not passed. If blocked, explain the blocker and propose the smallest safe action to unblock it.

## 9. First task when Claude opens the project

Do **not** immediately build the whole system.

Start with **Phase 0: Workspace reconnaissance and implementation plan**. Inspect the actual workspace, compare it with this guide, and return:

1. Current repository and environment state.
2. Existing implementation and reusable code.
3. Missing prerequisites and access requirements.
4. Proposed Phase 1 file changes.
5. Risks, tests and exact Phase 1 acceptance criteria.
6. A short execution plan.

Wait for the user's approval of the Phase 1 plan before making broad changes. Once approved, execute Phase 1 in small increments and report evidence.

---

## 10. Project-specific research reminders

The central portfolio contribution should be demonstrated through evidence:

- Public RDD2022 benchmark baseline.
- Geographically separated local-domain evaluation.
- Controlled local fine-tuning and annotation-budget comparison.
- Calibration/uncertainty and human-review evaluation.
- Geospatial reporting and cautious repeated-survey association.
- Reproducible deployment and documented limitations.

Longitudinal statuses must be conservative:

- **New:** no reliable earlier match was found; this does not prove the damage is new.
- **Persistent:** comparable observations support a match across surveys.
- **Potentially repaired:** a prior detection is absent in a later comparable survey; human verification is required.
- **Needs review:** matching or image comparability is uncertain.

Never describe these labels as confirmed physical repair or engineering severity without suitable ground truth.
