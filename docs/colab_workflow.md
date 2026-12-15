# Google Colab workflow

The development laptop has no CUDA GPU and about 16 GB of free disk, while the RDD2022 archive is
13.26 GB. All full-dataset work (audit, hashing, conversion, training) therefore runs on Colab.

## Storage model

| Location | Lifetime | Holds |
|---|---|---|
| `/content/data` (Colab VM disk) | One session | Downloaded and extracted archive; YOLO label files written next to the images |
| `/content/drive/MyDrive/RoadGuard` (Google Drive) | Persistent | Audit outputs, hashes, manifests, env snapshots, checkpoints, run directories, MLflow store |
| Git repository | Permanent | Code, configs, **committed split manifests**, text/CSV reports. No images or weights |

The archive is downloaded again each session and verified (size + md5) before use. If your Drive has
≥ 14 GB free, pass `--archive-dir /content/drive/MyDrive/RoadGuard/raw` to keep a verified copy on Drive.

## Session procedure

1. Open the notebook from GitHub in Colab (File → Open notebook → GitHub).
2. For training notebooks select a GPU runtime (Runtime → Change runtime type).
3. Set `REPO_REF` in the bootstrap cell. **Use a commit SHA for any run you intend to report.**
4. Run the bootstrap cell. It mounts Drive, clones the repo, installs pinned dependencies
   (`requirements-colab.txt`) on top of Colab's preinstalled CUDA PyTorch, and prints the commit SHA.
5. Run `roadguard env-info` and keep the JSON with the run's outputs.
6. Run `roadguard download --paths configs/paths/colab.yaml --extract`. The per-subset inner zips are
   extracted in place (no temporary copies). The unlabelled official `test/` images are skipped unless
   `--include-test` is given. Peak VM disk use is about 25 GB (13.3 GB archive + extracted training images).

## Dependency strategy on Colab

Colab ships its own CUDA build of PyTorch and many scientific packages. We do **not** reinstall
torch/numpy/pandas there, because pinning them can break the runtime. `requirements-colab.txt`
constrains only the packages our code depends on and Colab does not manage (Ultralytics, MLflow,
imagehash). Exact versions of everything, including Colab's torch/CUDA, are recorded per run by
`roadguard env-info`.

## Disconnects and resumption

* Phase 1 outputs are written straight to Drive, so a disconnect loses at most the stage in progress.
  Re-run that stage.
* Phase 2 training writes checkpoints to Drive and resumes from `last.pt` (documented in Phase 2).

## Bringing results back to Git

Small outputs (manifests, audit CSV/Markdown, summaries) are zipped by the last cell of notebook 02 and
committed to `data_splits/` and `reports/dataset_audit/`. Images, label folders and `samples/` are never
committed.
