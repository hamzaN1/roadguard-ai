# RoadGuard AI — Implementation Plan

**Status:** Proposed. Awaiting approval of Phase 1. See `docs/phase0_report.md` for the observed workspace state.
**Principle:** Build a reproducible ML pipeline first (Phases 1–2). Application work (Phases 6–8) starts only after a baseline can be reproduced from config.

All dataset sizes, counts and metrics below are **targets or to-be-measured values**, never results.

---

## Key decisions (proposed; confirm or override)

| # | Decision | Default proposed | Rationale |
|---|---|---|---|
| D1 | Where RDD2022 lives | Downloaded **inside Colab** to `/content` each session, verified by md5. Only small outputs (manifests, YOLO label text files, audit reports, checkpoints, MLflow) persist on Drive | 13.26 GB zip; 15.8 GB free locally; Drive quota likely tight |
| D2 | Evaluation splits | Carve **train / val / test** from the labelled `train/` folders (official test is unlabelled). Proposed ratio 70/15/15 by **group**, stratified by country | Only labelled data can be evaluated |
| D3 | Group key for leakage safety | Exact duplicates + **geometrically verified near duplicates** (pHash candidates up to distance 12, ORB + RANSAC homography ≥ 15 inliers), merged with union-find. Filename-sequence blocks are supported but disabled | No route metadata. Updated after the full-data audit: filename order is not capture order, and pHash alone either leaks or chains unrelated scenes. Evidence in `docs/data_dictionary.md` |
| D4 | Classes | D00 longitudinal crack, D10 transverse crack, D20 alligator crack, D40 pothole → YOLO ids 0–3. All other labels are dropped and counted | Matches the CRDDC four-class task and `label_map.pbtxt` |
| D5 | Images with no retained boxes | Kept as **background negatives**; count reported; optional cap via config | Reduces false positives; transparent |
| D6 | `China_Drone` | **Excluded** from the baseline (config flag); counts reported anyway | Aerial viewpoint ≠ vehicle-mounted deployment domain |
| D7 | Python | Project venv; **match Colab's Python minor version** (verify; likely 3.12) | Same pins locally and in Colab |
| D8 | Packaging | `pyproject.toml` (src layout, extras `dev`, `train`) + a pinned `requirements-lock.txt` | Simple, pip-only; no new tooling |
| D9 | Tracking | MLflow with SQLite backend + artifact dir, synced to Drive | Local, free, no server needed for Phases 1–5 |

---

## Phase 1 — Repository, environment and RDD2022 data pipeline

### P1.1 Repository structure and Git hygiene
- **Files:** `.gitignore`, `.gitattributes`, `README.md`, `.env.example`, empty package skeleton `src/roadguard/{__init__,common,data,models,evaluation}/`, `reports/dataset_audit/.gitkeep`, `artifacts/` (ignored).
- **Approach:** `git init` on branch `main`, integrate work on `dev` (the only other branch pushed to GitHub); feature branches stay local and merge into `dev`, and `dev` merges into `main` when a phase gate passes. Ignore `data/`, `artifacts/`, `*.pt`, `*.onnx`, `mlruns/`, `mlflow.db`, `runs/`, `.venv/`, `.env`, `*.zip`, image extensions under data folders, and generated sample grids. Small, meaningful commits.
- **Dependencies:** Git (installed).
- **Tests:** `git check-ignore` assertions for representative paths (script in `tests/test_gitignore.py`).
- **Deliverables:** Initialised repo with skeleton; first commit.
- **Acceptance:** `git status` clean after commit; no data, weights or secrets tracked; ignore test passes.

### P1.2 Python environment and pinned dependencies
- **Files:** `pyproject.toml`, `requirements-lock.txt`, `src/roadguard/common/env_info.py`, `docs/environment.md`.
- **Approach:** Create `.venv` with the Colab-matching Python. Core deps: numpy, opencv-python-headless, pillow, pyyaml, pydantic, pandas, imagehash, tqdm. `train` extra: torch, torchvision, ultralytics, mlflow. `dev` extra: pytest, pytest-cov, ruff, mypy. Generate the lock with `pip freeze`. Local torch is the CPU build; Colab uses its preinstalled CUDA torch, and the notebook installs the remaining pins. `env_info.py` records Python, torch, CUDA, Ultralytics, OpenCV, numpy and git SHA to JSON; every run calls it.
- **Dependencies:** Approval to create the venv (and to install Python 3.12 if chosen).
- **Tests:** `tests/test_env_info.py` (keys present, JSON serialisable); `python -c "import roadguard"`.
- **Deliverables:** Reproducible install command; `docs/environment.md` with the actual versions recorded.
- **Acceptance:** `pip install -e ".[dev]"` succeeds in a fresh venv; `ruff check`, `mypy src` and `pytest` all run (green).

### P1.3 Configuration-driven paths
- **Files:** `configs/dataset.yaml`, `configs/paths.local.yaml`, `configs/paths.colab.yaml`, `src/roadguard/common/config.py`.
- **Approach:** Pydantic models load the YAML. Paths are resolved from `ROADGUARD_DATA_ROOT` / `ROADGUARD_ARTIFACT_ROOT` env vars or the selected paths file. No absolute developer paths in code. The loader validates required keys at startup and fails with a clear message.
- **Dependencies:** P1.2.
- **Tests:** `tests/test_config.py`: valid load, missing key → error, env override, relative path resolution.
- **Deliverables:** Typed config objects used by every CLI.
- **Acceptance:** `grep` finds no hardcoded user paths in `src/`; config tests pass.

### P1.4 Google Colab workflow
- **Files:** `notebooks/00_colab_bootstrap.ipynb` (or a bootstrap cell shared by notebooks 01–04), `src/roadguard/common/colab.py`, `docs/colab_workflow.md`.
- **Approach:** The bootstrap mounts Drive, clones the repo at a pinned commit, installs from the lock (excluding torch), sets the env vars to `paths.colab.yaml`, runs `env_info`, then downloads and md5-verifies the RDD2022 zip into `/content` (or copies it from Drive if you store it there) and extracts it. Notebooks only call `src/` functions. Outputs go to `Drive/RoadGuard/{manifests,labels,reports,runs,mlflow}`.
- **Dependencies:** Google account, Drive quota, P1.2–P1.3.
- **Tests:** `colab.py` unit tests for path/md5 helpers (mocked). A manual Colab run log is saved to `reports/`.
- **Deliverables:** One-click bootstrap; documented resume procedure.
- **Acceptance:** A fresh Colab session reaches the "data ready" state using only the documented steps; md5 matches `b62bd51d2ffcfaa76c60f234f0cc2bb3`.

### P1.5 RDD2022 acquisition and integrity
- **Files:** `src/roadguard/data/acquire.py`, `configs/dataset.yaml` (source URL, md5, size, DOI), `docs/data_dictionary.md` (provenance and license section).
- **Approach:** Download from the official figshare record only; verify size and md5; record DOI and version. Confirm license terms and record them. Never commit raw images.
- **Dependencies:** P1.4; license confirmation.
- **Tests:** `tests/test_acquire.py`: checksum verification on a small temp file, mismatch → error.
- **Deliverables:** Provenance record (`reports/dataset_audit/provenance.json`).
- **Acceptance:** Checksum verified in Colab; license status documented (confirmed or explicitly "unconfirmed, images not redistributed").

### P1.6 Annotation parsing and dataset audit
- **Files:** `src/roadguard/data/voc.py`, `src/roadguard/data/audit.py`, `notebooks/01_dataset_audit.ipynb`, `reports/dataset_audit/{audit.md, counts_by_country_class.csv, label_set.csv, issues.csv, image_sizes.csv}`.
- **Approach:** Parse every XML defensively (missing `size`, float coordinates, swapped or out-of-bounds boxes, unknown names). Check image↔XML pairing, unreadable or corrupt images (OpenCV + PIL), actual versus declared dimensions, and zero-area or degenerate boxes. Report images and instances per country × label, empty-label images, the box-size distribution and the filename pattern. Render a sample annotation grid (kept on Drive, not committed until the license is confirmed).
- **Dependencies:** P1.5.
- **Tests:** `tests/test_voc.py` with synthetic XML fixtures: normal, missing size, out-of-bounds box, unknown class, malformed XML.
- **Deliverables:** An audit report generated **from the actual data**, with every number traceable to a CSV.
- **Acceptance:** Audit runs end to end on the full dataset; every issue category has a count and a documented handling rule.

### P1.7 Four-class annotation mapping
- **Files:** `configs/dataset.yaml` (`class_map`, `drop_labels`, `include_subsets`), `src/roadguard/data/classes.py`.
- **Approach:** Explicit mapping `{D00:0, D10:1, D20:2, D40:3}` with names. Every other label observed in P1.6 is listed in `drop_labels`; **an unlisted unknown label raises an error** rather than being silently dropped. Background-image policy per D5.
- **Dependencies:** P1.6 (the observed label set).
- **Tests:** `tests/test_classes.py`: mapping, drop, unknown label → error, ids contiguous 0..3.
- **Deliverables:** Mapping table in `docs/data_dictionary.md` with per-class counts before and after mapping.
- **Acceptance:** Mapping is explicit, consistent with `label_map.pbtxt`, and every dropped instance is counted.

### P1.8 YOLO conversion and validation
- **Files:** `src/roadguard/data/convert.py`, `src/roadguard/data/validate.py`, `notebooks/02_prepare_data.ipynb`.
- **Approach:** VOC `(xmin, ymin, xmax, ymax)` → YOLO normalised `(cx, cy, w, h)` using the **actual image dimensions**. Clip to bounds with a logged count; drop degenerate boxes with a logged count. Write labels under the Drive output root and generate an Ultralytics `data.yaml` pointing at image lists from the split manifests (no image copying). A validator re-reads every label file: ids in range, values in [0, 1], positive w/h, one file per image, and a round-trip within tolerance.
- **Dependencies:** P1.6, P1.7.
- **Tests:** `tests/test_convert.py` (known-answer conversions, clipping, round-trip), `tests/test_validate.py` (injected bad labels are detected).
- **Deliverables:** Converted label set, `conversion_log.json`, `data.yaml`.
- **Acceptance:** The validator reports 0 errors on the converted set; clip/drop counts are documented.

### P1.9 Duplicate detection and leakage-safe splitting
- **Files:** `src/roadguard/data/dedup.py`, `src/roadguard/data/split.py`, `src/roadguard/data/manifest.py`, `data_splits/` (manifests are small CSVs and **are committed**), `reports/dataset_audit/leakage.md`.
- **Approach:** SHA-256 for exact duplicates; pHash with a Hamming threshold chosen by inspecting a sample of pairs (documented) for near duplicates. Group key per D3, merged with union-find. Group-level split stratified by country with a fixed seed. Manifest rows: `image_id, country, group_id, split, sha256`; manifest SHA-256 recorded. The test manifest is frozen once created.
- **Dependencies:** P1.6.
- **Tests:** `tests/test_split.py`: no group spans partitions, no SHA-256 or near-duplicate cluster spans partitions, same seed → identical manifest, ratios within tolerance.
- **Deliverables:** `train.csv`, `val.csv`, `test.csv` plus a leakage report (cross-partition duplicate count, expected 0, with any exceptions explained).
- **Acceptance:** Re-running produces byte-identical manifests; the leakage checks pass; the grouping assumptions and limitations are written down.

### P1.10 Automated tests and CI
- **Files:** `tests/conftest.py` (builds a synthetic mini VOC dataset in `tmp_path`, with no real images in Git), `.github/workflows/ci.yml`, `ruff`/`mypy`/`pytest` config in `pyproject.toml`.
- **Approach:** Unit tests for all of the above, plus one **end-to-end CPU test**: synthetic VOC → audit → convert → split → validate. CI runs ruff, mypy and pytest on push (active once a GitHub remote exists).
- **Dependencies:** P1.1–P1.9.
- **Tests:** The suite itself; coverage report for `src/roadguard/data`.
- **Deliverables:** A green local test run with its output pasted into the session report.
- **Acceptance:** `pytest` passes locally; `ruff check` and `mypy src` are clean.

**Phase 1 gate (CLAUDE.md):** audit report generated from real data ✔ explicit class mapping ✔ converted labels pass validation ✔ reproducible manifests ✔ no unexplained group or duplicate leakage ✔ tests pass ✔.

**Phase 1 gate result (2026-12-15, evidence in `reports/dataset_audit/` and `data_splits/rdd2022/`):**

| Criterion | Result |
|---|---|
| Audit report from real data | Passed: full decode of all 38,385 images (`audit.md`) |
| Explicit, consistent class mapping | Passed: 4 classes kept, 8 labels dropped and counted (`conversion_stats.json`) |
| Converted labels pass validation | Passed: 35,984 files, 0 issues (`validation.json`) |
| Reproducible split manifests | Passed, narrowly: the split is deterministic given the recorded edges (a re-run gave a byte-identical manifest, SHA-256 `53df7d8d…`). Its inputs, `hashes.csv` (SHA-256 `4564572…`) and `verified_pairs.csv` (`e27e5fb2…`), are on Drive, not in Git. Hashing and ORB matching from scratch were not re-run and may vary with the OpenCV/libjpeg build |
| No unexplained leakage | **Open.** 0 violations among verified pairs, but random-pair tests show same-scene pairs that pHash never proposes (pHash distance 16–44) crossing splits: 3 of 1,000 random China_MotorBike pairs and 1 of 1,000 India pairs (`random_baseline_summary.csv`). Decision pending |
| Tests pass | Passed: 107 tests, ruff and mypy strict clean, CI green |

**Phase 1 gate re-check (2026-12-19, after the embedding-candidate re-split).** The split above was
superseded before any training used it. Details are in `docs/data_dictionary.md` under "Committed split".

| Criterion | Result |
|---|---|
| Reproducible split manifests | Passed: `split_edges.csv` (48,384 verified edges) is now committed, and `tests/test_committed_split.py` rebuilds the manifest locally byte for byte (SHA-256 `27cd203f…`) and checks the config fingerprint. The upstream hashing, embedding and ORB stages were not re-run on another machine |
| No unexplained leakage | Passed, with documented residual risk: 0 violations; 0 cross-split candidates with ≥ 15 inliers; the 16 random-sample same-place pairs no longer cross splits (13 grouped, 3 in the same split by chance). Residual: 2,327 cross-split candidates with 10–14 inliers; same-place pairs that neither candidate source proposes are unmeasured |
| Converted labels pass validation | Passed: re-run at `9262f7b`, 35,984 files, 0 issues |
| Tests pass | See the session report for this commit |

Not yet verified: a fresh Colab session running notebooks 01 and 02 top to bottom. The audit was run
stage by stage through the same CLI. The RDD2022 licence remains unconfirmed, so no images are
redistributed.

---

## Phase 2 — YOLO11n baseline, MLflow, evaluation

### P2.1 Smoke tests
- **Files:** `configs/baseline.yaml`, `configs/smoke.yaml`, `src/roadguard/models/train.py`.
- **Approach:** Local CPU run: synthetic fixture, `yolo11n.pt`, 1 epoch, `imgsz=320`, to prove the pipeline. Then a short Colab GPU run (a small subset, a few epochs) to measure epoch time and decide the full-run budget.
- **Dependencies:** Phase 1; Colab GPU; `train` extra.
- **Tests:** `tests/test_train_smoke.py` (marked `slow`; CPU; asserts the run dir, `last.pt` and metadata exist).
- **Deliverables:** Measured seconds/epoch on the Colab GPU.
- **Acceptance:** Both smoke runs complete and write artifacts to the configured roots.

### P2.2 Baseline training
- **Approach:** All of model, imgsz, batch, epochs, seed, augmentation and paths come from `baseline.yaml`; `deterministic=True` where supported. Output to Drive; `resume` after disconnects. Model selection uses **val only**.
- **Acceptance:** A clean run is reproducible from config plus the commit SHA, with checkpoint and metadata saved.

### P2.3 MLflow tracking
- **Files:** `src/roadguard/common/tracking.py`.
- **Approach:** Verify the Ultralytics built-in MLflow callback against the pinned versions. If it works, use it and add our own params (config hash, manifest SHA-256s, env_info, git SHA); otherwise log explicitly. Store locally in `/content` and sync to Drive.
- **Tests:** `tests/test_tracking.py` against a temp file store.
- **Acceptance:** Each run has its params, metrics, config, manifests and env info logged and retrievable.

### P2.4 Evaluation
- **Files:** `src/roadguard/evaluation/{metrics.py, failure_cases.py}`, `notebooks/04_baseline_evaluation.ipynb`, `reports/experiments/<run_id>/`.
- **Approach:** mAP@50, mAP@50:95, per-class AP/P/R, a confusion matrix, and FP/FN galleries on **val**. The **test split is evaluated once**, after model selection is frozen, by a script that refuses to run without a `--final` flag and logs the invocation.
- **Acceptance:** Every reported metric links to a saved artifact; failure cases and limitations are documented.

### P2.5 Latency, export and model card
- **Files:** `src/roadguard/models/{latency.py, export.py}`, `reports/model_cards/yolo11n_baseline.md`.
- **Approach:** Latency with device, batch, imgsz, warm-up iterations and timing method documented. ONNX export with a parity check (mAP delta on val) recorded.
- **Acceptance:** The model card states the data, splits, metrics with their artifact paths, limitations, the licence (AGPL Ultralytics; RDD2022 terms) and non-comparability with CRDDC.

**Phase 2 gate:** per CLAUDE.md §5.

---

## Phases 3–8 — execution outline (detailed planning happens at each phase start)

| Phase | Depends on | Plan summary | Blocker / owner |
|---|---|---|---|
| **3 Local dataset & domain gap** | Phase 2; **your local images** | Collection protocol (`docs/local_collection_protocol.md`), privacy (face/plate blurring), metadata schema (route, survey, time, device, GPS quality), annotation guide with the same four classes, second-reviewer subset with disagreement log, route-grouped split, baseline evaluated on the local test set with bootstrap CIs | **You:** capture, permission, annotation effort. Tool choice (e.g. CVAT/Label Studio) to be agreed |
| **4 Local fine-tuning** | Phase 3 | Fine-tune from the baseline with annotation budgets (e.g. 10/25/50/100 % of the local train set), identical eval settings, class-wise gains and regressions; augmentation comparison only after this | Blocked by Phase 3 data |
| **5 Uncertainty & active learning** | Phase 4 | Raw confidence baseline → TTA → small ensemble if compute allows; reliability diagrams and detection ECE on val; risk–coverage; review-routing thresholds chosen on val; active-learning ranking vs a random baseline at equal budgets | Colab compute |
| **6 FastAPI + PostGIS** | Reproducible inference (Phase 2 minimum) | Entities per CLAUDE.md; SQLAlchemy + GeoAlchemy2 + Alembic; SRID 4326 with a GiST index; isolated model loader that fails clearly; upload limits; testcontainers-style disposable test DB | Pinned `postgis/postgis` image |
| **7 React dashboard** | Phase 6 | Vite + React + TS, typed client generated from OpenAPI, Leaflet map with location provenance, review queue, clear "unreviewed detection" labelling, Vitest + Testing Library | — |
| **8 Docker & deployment** | Phases 6–7 | Compose (api, db, frontend), non-root multi-stage images, healthchecks, explicit migration step, `.env.example`, backup/restore docs, CI quality gates, clean-clone walkthrough. No public deployment without approval | Public exposure needs your approval |

---

## Phase 1 execution order (small commits)

1. P1.1 repo skeleton + `.gitignore` → commit
2. P1.2 venv, `pyproject`, lock, `env_info` → commit
3. P1.3 config loader + tests → commit
4. P1.6/P1.7 VOC parser + class mapping + tests (synthetic fixtures) → commit
5. P1.8 converter + validator + tests → commit
6. P1.9 dedup + grouped split + manifests + tests → commit
7. P1.10 end-to-end synthetic test + CI → commit
8. P1.4/P1.5 Colab bootstrap → **run the real audit in Colab** → audit report, manifests → commit
9. Phase 1 gate review and report

Steps 1–7 need no dataset and run locally. Step 8 needs Colab and Drive.
