# Environments

**Supported Python: 3.13.** Google Colab runs Python 3.13 (3.13.18 observed on 2026-12-15), so local
development, CI and Colab all use the same minor version.

## Local development (recorded 2026-12-15)

| Item | Value |
|---|---|
| OS | Windows 11 |
| CPU / GPU | Intel i5-8365U (4C/8T), 15.7 GB RAM; Intel UHD 620, **no CUDA** |
| Python | 3.13.4 (project venv `.venv`) |
| torch | 2.15.0 (CPU build from PyPI) |
| ultralytics / mlflow | 8.4.239 / 3.18.1 |
| numpy / pandas / pillow | 2.5.5 / 2.3.3 / 13.0.0 |
| opencv-python | 5.1.0.95 |
| pydantic / imagehash | 2.14.4 / 5.0.3 |
| pytest / ruff / mypy | 9.2.0 / 0.17.7 / 2.4.1 |

The exact set of pinned packages is in `requirements-lock.txt`.

### Setup

```bash
py -3.13 -m venv .venv
.venv/Scripts/python -m pip install -r requirements-lock.txt
.venv/Scripts/python -m pip install -e . --no-deps
.venv/Scripts/python -m pytest
```

### Quality gates (the same commands CI runs)

```bash
ruff check src tests
ruff format --check src tests
mypy            # strict mode, configured in pyproject.toml
pytest -m "not slow"
```

## Lock-file policy

* `pyproject.toml` declares compatible ranges. `requirements-lock.txt` is the exact local resolution
  (Windows, CPU torch). Regenerate it with `pip freeze --exclude-editable` after any dependency change,
  and commit both files together.
* **pandas is capped below 3** (`pandas>=2.1,<3`). Colab ships pandas 2.x, and pandas 3 changes
  copy/string semantics and its type stubs. Lifting the cap is a deliberate, tested change.
* `requirements-colab.txt` constrains only the packages Colab does not preinstall. Colab's own
  torch/numpy/pandas are recorded per run rather than pinned.
* CI installs `-e ".[dev]" -c requirements-lock.txt` on Linux, Python 3.13, so it uses the same pinned
  versions as local development. Training extras are not needed for the unit tests.

## Colab (observed 2026-12-15, notebook 01 run)

| Item | Value |
|---|---|
| Python | 3.13.18 |
| VM | 2 vCPU, 12 GB RAM, 115 GB disk (CPU runtime) |
| numpy / pandas / pillow | 2.4.6 / 2.2.3 / 13.0.0 (Colab-managed) |
| torch | 2.14.1+cpu on the CPU runtime (GPU runtimes ship a CUDA build) |

Every run records its versions with
`roadguard env-info --output $ROADGUARD_ARTIFACT_ROOT/env/<notebook>.json`.
See [`colab_workflow.md`](colab_workflow.md).
