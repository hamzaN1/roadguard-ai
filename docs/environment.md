# Environments

## Local development (recorded 2026-12-15 by `roadguard env-info`)

| Item | Value |
|---|---|
| OS | Windows 11 (`Windows-10-10.0.26200-SP0`) |
| CPU / GPU | Intel i5-8365U (4C/8T), 15.7 GB RAM; Intel UHD 620, **no CUDA** |
| Python | 3.10.11 (project venv `.venv`) |
| torch / torchvision | 2.14.1+cpu / 0.29.2 |
| ultralytics | 8.4.239 |
| mlflow | 3.18.1 |
| opencv-python | 5.1.0.95 (pulled in by Ultralytics) |
| numpy / pandas / pillow | 2.2.6 / 2.3.3 / 12.3.0 |
| pydantic / imagehash | 2.14.4 / 5.0.3 |
| pytest / ruff / mypy | 9.2.0 / 0.17.7 / 2.4.1 |

The exact set of 128 pinned packages is in `requirements-lock.txt`.

### Setup

```bash
py -3.10 -m venv .venv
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

* `pyproject.toml` declares minimum versions. `requirements-lock.txt` is the exact local resolution
  (Windows, CPU torch). Regenerate it with `pip freeze --exclude-editable` after any dependency change
  and commit both files together.
* `requirements-colab.txt` constrains only the packages Colab does not preinstall. Colab's own torch/CUDA
  build is recorded per run rather than pinned.
* CI installs `-e ".[dev]" -c requirements-lock.txt` on Linux for Python 3.10 and 3.12, so it uses the
  same pinned versions as local development. Training extras (torch, Ultralytics, MLflow) are not needed for the unit
  tests.

## Colab

Colab's Python and CUDA versions are not pinned. They are recorded on each run by
`roadguard env-info --output $ROADGUARD_ARTIFACT_ROOT/env/<notebook>.json`. See
[`colab_workflow.md`](colab_workflow.md).
