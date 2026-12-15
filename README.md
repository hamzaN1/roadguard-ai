# RoadGuard AI

A research-led, end-to-end road-damage detection and monitoring platform.

> **Status: Phase 1 (data pipeline) nearly complete on `dev`: one leakage question is open; Phase 2 not started.** No model
> has been trained and no metrics exist yet. The leakage-aware RDD2022 split is committed in
> [`data_splits/rdd2022/`](data_splits/rdd2022/) and documented in [`docs/data_dictionary.md`](docs/data_dictionary.md).
> See [`docs/implementation_plan.md`](docs/implementation_plan.md) for the phased plan and
> [`docs/phase0_report.md`](docs/phase0_report.md) for the initial assessment.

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
