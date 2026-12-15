# RoadGuard AI — Phase 0 State-of-Project Report

**Date:** 2026-12-15
**Scope:** Workspace reconnaissance only (CLAUDE.md §9). Nothing was installed, downloaded, initialised or modified apart from creating this file and `docs/implementation_plan.md`.

---

## 1. What already exists

| Item | Finding (observed) |
|---|---|
| Project directory | `roadguard-ai/` contains **only `CLAUDE.md`**. No source, configs, notebooks, tests, docs, Docker files or data. |
| Git | **Not a Git repository.** No history, branches or remote. Git 2.54.0 is installed; a global `user.name` is set; an SSH key exists in `~/.ssh`. GitHub CLI (`gh`) is **not** installed. |
| Python | Python 3.10.11 (default on PATH) and 3.13.4 (via `py -3.13`). No conda, no `uv`. No project virtual environment. |
| Global Python 3.10 packages | torch 2.12.0+cpu, opencv (cv2) 4.10.0, numpy 2.2.6, pandas 2.3.3, Pillow 12.2.0, PyYAML 6.0.2, fastapi 0.141.1, SQLAlchemy 2.0.35. **Missing:** ultralytics, torchvision, mlflow, pytest, imagehash, geoalchemy2. `torch.cuda.is_available()` → `False`. |
| Node | Node v24.12.0, npm 11.6.2. |
| Docker | Docker 29.8.2, Docker Compose v5.5.1, daemon running. Local images: `postgres:18` (no PostGIS) and an unrelated `emergence:dev` (leave untouched). |
| Hardware | Intel Core i5-8365U (4C/8T), 15.7 GB RAM, Intel UHD Graphics 620 (**no CUDA GPU**). |
| Disk | **C: has 15.8 GB free.** |
| Datasets / weights | None found in the project, Desktop, Downloads or Documents (searched for `*rdd*`, `*road*damage*`, `*.pt`, `yolo11*`). |

### RDD2022 source facts (verified from the figshare API, 2026-12-15)

- Record: figshare article 21431547, DOI `10.6084/m9.figshare.21431547.v1`, version 1, published 2022-10-29.
- Files: `RDD2022_released_through_CRDDC2022.zip`, **13,264,172,619 bytes (~13.26 GB)**, md5 `b62bd51d2ffcfaa76c60f234f0cc2bb3`; plus `Directory_Structure_CRDDC_RDD2022.txt`, `File_List_CRDDC_RDD2022.txt` and `label_map.pbtxt`.
- Directory structure (from the published listing): `RDD2022/{Japan, India, Czech, Norway, United_States, China_MotorBike, China_Drone}/train/{images, annotations/xmls}`. **Every `test/` folder has `images/` only, with no annotations.** `China_Drone` has no `test/` folder.
- `label_map.pbtxt` defines four labels: D00 (id 1), D10 (2), D20 (3), D40 (4).
- **License: the figshare API returns `null`.** The arXiv paper itself is CC BY-SA 4.0, but that licenses the paper, not necessarily the dataset. **Unresolved; must be confirmed before redistributing any images (including sample visualisations in a public repo).**
- Reported (not yet measured by us): 47,420 images, >55,000 damage instances, six countries. Third-party sources report labels beyond the four classes (e.g. D43, D44, D50, Repair) in the released XMLs. **To be measured in the Phase 1 audit.**
- Annotation file format: XML under `annotations/xmls` (PASCAL-VOC style is expected but **unverified** until we parse real files).

## 2. What is missing

Everything in the CLAUDE.md layout: `README.md`, `.gitignore`, `.env.example`, `pyproject.toml`/pinned dependencies, `configs/`, `src/roadguard/`, `notebooks/`, `tests/`, `reports/`, `docs/` (other than this report), `app/`, `docker-compose.yml` and CI. Also missing: a project virtual environment, the dataset, any trained model, any MLflow store, and a PostGIS image.

## 3. What can be reused

- **Tooling:** Git, Docker + Compose, Node 24 / npm (Phase 7) and the Python launcher (`py`) for creating a venv.
- **Docker:** the running daemon. `postgres:18` is **not** directly reusable because PostGIS is required; Phase 6 will pin a `postgis/postgis` image.
- **Global packages:** not reused. The global 3.10 site-packages has unrelated pins (e.g. fastapi 0.141) and a CPU-only torch. The project must use an isolated venv to stay reproducible.
- **No code to reuse.** This is a greenfield build.

## 4. What needs to be corrected or clarified (in the brief, not in code)

1. **Phase boundaries.** The session brief's "Phase 1" includes YOLO11n training, MLflow and evaluation. CLAUDE.md puts those in **Phase 2**, behind a separate acceptance gate. The plan keeps them as Phase 1 (data) → Phase 2 (baseline) with distinct gates.
2. **"Begin Phase 1–4 after approval."** Phases 1–2 can proceed. **Phase 3 requires locally collected, permissioned and annotated road images, which only you can supply.** Phase 4 (local fine-tuning) depends on Phase 3. I can prepare protocols, annotation guides and tooling for Phases 3–4, but I cannot complete those gates without local data.
3. **RDD2022 has no labelled test split.** CLAUDE.md says to preserve official benchmark splits "when required for comparability". The official test images are unlabelled, and the CRDDC'2022 evaluation server cannot be assumed to be available. **Our validation and held-out test sets must both be carved from the labelled `train/` data.** Results are therefore **not directly comparable** to CRDDC leaderboard F1 scores, and the report must say so.
4. **No route/survey metadata.** RDD2022 has no route IDs, so CLAUDE.md's grouped-split requirement needs a proxy grouping strategy (see the plan). That strategy is an assumption until the audit confirms filename/sequence structure.
5. **Domain heterogeneity.** `China_Drone` is aerial imagery, while the other subsets are vehicle- or motorbike-mounted. Including it in a dash-cam-oriented baseline is a modelling decision; the plan defaults to excluding it via config, pending your decision.

## 5. Dependencies and access required

| Requirement | Why | Owner |
|---|---|---|
| **Google account with Colab** (free T4 or better; Pro helps with session limits) | No local CUDA GPU; all real training runs in Colab | You |
| **Google Drive space**: ≥ ~5 GB minimum for checkpoints/runs/manifests; **≥ ~30 GB if you want to keep the 13.26 GB zip on Drive** | Persistent artifacts across Colab disconnects. The free 15 GB tier cannot comfortably hold the zip + outputs | You: confirm quota |
| **RDD2022 license confirmation** | Governs whether sample images may appear in a public repo or demo | You and me (check paper/CRDDC terms) |
| **Local Python 3.12 (recommended)** or reuse 3.10 | Match the Colab runtime's Python version (verify in Colab first) to avoid dependency drift | You approve the install |
| **GitHub remote** (optional now) | CI (GitHub Actions) only runs once a remote exists. SSH key present; `gh` not installed | You |
| **Local road images + permission** | Phases 3–4 | You |
| **Colab MCP connection** (optional) | Lets me run audit/training cells and read real outputs directly | You, at the start of the Phase 1 audit |

## 6. Architectural and research risks

| Risk | Impact | Mitigation |
|---|---|---|
| **Disk: 13.26 GB zip vs 15.8 GB free locally** | Cannot download and extract RDD2022 locally | All full-data work happens in Colab. Local work uses a tiny synthetic fixture and, optionally, a small extracted subset (< 1 GB) for visual checks |
| **No GPU locally** | Local training is impractical | Local CPU smoke test only (a few images, 1 epoch, small `imgsz`); full runs on Colab |
| **Colab disconnects / time limits** | Lost training progress | Checkpoints and run dirs written to Drive; Ultralytics `resume=True` from `last.pt`; documented resume procedure |
| **MLflow store on Drive (FUSE)** | SQLite locking/corruption over Drive FUSE | Write the tracking store to `/content` during the run and sync to Drive at checkpoints/run end, or use a file-based artifact root on Drive. Verified in Phase 2 |
| **Test-set leakage via near-duplicate frames** | Inflated metrics | Exact (SHA-256) + perceptual-hash duplicate clustering and sequence-block grouping; group-level splits; automated isolation tests |
| **Unlabelled official test split** | Results not comparable to CRDDC | State this explicitly; report on our own frozen held-out split |
| **Extra label classes / inconsistent annotations across countries** | Silent class-mapping errors | Audit the actual label set first; explicit mapping in `configs/dataset.yaml`; drop-and-count policy; unit tests |
| **Ultralytics licence (AGPL-3.0)** | Constrains distribution of a network-served application built on it | Acceptable for an open-source portfolio repo; document it in README/model card; revisit before any closed or commercial deployment |
| **Version drift (torch / ultralytics / mlflow / numpy 2)** | Non-reproducible runs | Pinned lock file; record versions in every run's metadata; the Colab notebook installs from the same pins |
| **Dataset license unknown** | Publishing sample images could breach terms | Do not commit RDD2022 images; `.gitignore` all image data and generated sample grids until the license is confirmed |
| **Scope creep into app before the ML pipeline works** | A weak portfolio signal | Phase 6+ starts only after a reproducible baseline (CLAUDE.md order) |

## Sources

- [figshare: RDD2022 – The multi-national Road Damage Dataset released through CRDDC 2022](https://figshare.com/articles/dataset/RDD2022_-_The_multi-national_Road_Damage_Dataset_released_through_CRDDC_2022/21431547) (read via `https://api.figshare.com/v2/articles/21431547`)
- [arXiv 2209.08538: RDD2022: A multi-national image dataset for automatic Road Damage Detection](https://arxiv.org/abs/2209.08538)
- [arXiv 2211.11362: Crowdsensing-based Road Damage Detection Challenge (CRDDC'2022)](https://arxiv.org/abs/2211.11362)
- [A survey of vision-driven road-safety datasets noting extra RDD2022 labels](https://arxiv.org/pdf/2507.06513)
