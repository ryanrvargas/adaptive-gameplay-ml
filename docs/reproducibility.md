# Reproduce the project

The research is finished; this page is for someone who wants to check the results or run the game on a new computer. Keep the archived experiment results unchanged. We don't need BigQuery, the HPC, or the final holdout predictions for our normal verification.

## 1. Get the exact input files

Clone this repository (access is required while it is private) or download the code. Put the two original export ZIPs under `data/raw/`:

| File | SHA-256 |
| --- | --- |
| flood_it_audit.zip | `474e7ed636a5891ace36645fe5d5bc6b593be47b8f3abaef26ef9eee7ed67c79` |
| flood_it_extended.zip | `f199c364b41bd07130933624e35c39a825e586d74aafc547840b67ad4a9fda8a` |

The raw exports, prepared CSVs, model files and demo logs are kept outside Git. To reproduce our archived experiments exactly, a reviewer needs those original ZIPs. The included SQL files and Colab notebooks describe how the data was obtained; running a new export creates a new ZIP with its own manifest and timestamps, so it will not pass the frozen hash check even if the table content is unchanged. Do not edit the frozen hashes to make a new export pass.

## 2. Manual ML environment and quick verification

Use Python 3.11 (the Windows runs used 3.11.9; Linux checks used 3.12.14). From the repo root in PowerShell, create a new environment if needed:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-quickplay.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

On Linux/macOS use `python3.11 -m venv .venv` and `.venv/bin/python` instead. The baseline and quickplay requirements now share the same pinned manual environment. The five core ML versions match E04/E08; joblib and cloudpickle are pinned to the versions observed in the Windows run. AutoGluon and plotting tests may skip if those optional environments are not installed.

Run:

```powershell
.\.venv\Scripts\python.exe -m gameplay_ml.verify_reproducibility --quickplay-baselines
```

This regenerates both data splits in temporary folders, checks the archived source and train/test CSV hashes, confirms both five-fold protocols, and reproduces E01 and E05 validation metrics to within 1e-6. If you omit `--quickplay-baselines`, it only refits the smaller E01 validation experiment. It prints aggregate JSON, leaves existing results untouched and does **not** generate final-test predictions.

## 3. Separate AutoGluon and plotting environments

Do not install AutoGluon into the manual environment; its pinned library versions differ.

```powershell
py -3.11 -m venv .venv-automl
.\.venv-automl\Scripts\python.exe -m pip install -r requirements-automl.txt
.\.venv-automl\Scripts\python.exe -m pip check
.\.venv-automl\Scripts\python.exe -m unittest discover -s tests -p "test_train_automl.py" -v
.\.venv-automl\Scripts\python.exe -m unittest discover -s tests -p "test_quickplay_automl.py" -v
.\.venv-automl\Scripts\python.exe -m unittest discover -s tests -p "test_evaluate_quickplay.py" -v

py -3.11 -m venv .venv-plots
.\.venv-plots\Scripts\python.exe -m pip install -r requirements-plots.txt
.\.venv-plots\Scripts\python.exe -m pip check
.\.venv-plots\Scripts\python.exe -m unittest discover -s tests -p "test_plot*.py" -v
.\.venv-plots\Scripts\python.exe -m gameplay_ml.plot_results
.\.venv-plots\Scripts\python.exe -m gameplay_ml.plot_quickplay
```

The plots use only archived aggregate metrics. Output directories must be new; use `--output` to regenerate separately. The three environment files pin the packages used by the experiments, not every transitive dependency or OS library.

For a complete reproduction, follow the README commands for E01–E08, using new output directories and the same frozen protocols. E07 was configured for three models but LightGBM skipped in all five Windows folds, so the observed two-family result is not a full three-family comparison. A machine with more memory may train the third model and produce different results. E08 explicitly freezes the effective two-family AutoGluon configuration. Do not disable memory guards. Any held-out replay is for reproduction only, never further model selection or tuning.

## 4. Rebuild and run the game without final testing

The expanded game needs both frozen models. In the manual environment, use the existing E04 retention split and run:

```powershell
.\.venv\Scripts\python.exe -m gameplay_ml.demo_retention
.\.venv\Scripts\python.exe -m gameplay_ml.demo
```

Skip the retention rebuild if the correct local artifact already exists. If the retention split is missing, prepare it from `data/raw/flood_it_audit.zip`. If the original E08 loss model is missing, prepare quickplay and rebuild from training only:

```powershell
.\.venv\Scripts\python.exe -m gameplay_ml.prepare_quickplay data/raw/flood_it_extended.zip
.\.venv\Scripts\python.exe -m gameplay_ml.build_demo_model
.\.venv\Scripts\python.exe -m gameplay_ml.demo --model-dir results/demo_model
```

Skip split preparation if the exact split already exists. Both rebuilds verify the archived frozen protocols, read only training data, save in separate directories, and do not score the final test. Only load our own trusted artifacts. Visit http://127.0.0.1:8765 and use Ctrl+C to stop. See [demo instructions](demo.md) for scores and new local data collection. Nine demo tests and a two-model HTTP smoke test passed after the expansion. The earlier Docker verification below predates this change; rebuild the image for the latest source.

## 5. Docker verification

Docker now has separate `manual` (default), `automl` and `plots` build targets. It copies code, tests and aggregate archives, not the raw data or local models. The base is the Python 3.11 slim image; its patch version and OS packages can change. Build requires a working Docker installation and access to its base image and Python packages.

From a PowerShell terminal with Docker running:

```powershell
docker version
docker build --target manual -t adaptive-gameplay-ml:manual .
docker run --rm adaptive-gameplay-ml:manual pip check
docker run --rm adaptive-gameplay-ml:manual unittest discover -s tests -v
docker run --rm --mount "type=bind,source=$($PWD.Path)\data\raw,target=/app/data/raw,readonly" adaptive-gameplay-ml:manual gameplay_ml.verify_reproducibility
```

The read-only mount keeps the input files unchanged. The verification uses temporary files and the printed JSON is the result. Linux users can use `--mount "type=bind,source=$(pwd)/data/raw,target=/app/data/raw,readonly"`. To run other modules, replace the command after the image name; for training outputs, bind the local data and results directories read/write.

For the optional containers:

```powershell
docker build --target automl -t adaptive-gameplay-ml:automl .
docker run --rm adaptive-gameplay-ml:automl unittest discover -s tests -p "test_quickplay_automl.py" -v
docker build --target plots -t adaptive-gameplay-ml:plots .
docker run --rm adaptive-gameplay-ml:plots unittest discover -s tests -p "test_plot*.py" -v
```

The manual image was successfully built on Windows Docker Desktop (4.48.0, Engine 28.5.1, WSL 2) in 115.6 seconds. Python 3.11.18 inside the container matched the pinned core versions. 28 tests passed, seven optional AutoGluon/plotting tests skipped, and the read-only mounted data verification reproduced both split hashes and all 20 E01 validation records (maximum metric difference 1.36e-9). No holdout predictions or existing result changes. See [the archived reproducibility report](experiments/reproducibility_check.json). The optional AutoGluon and plotting Docker targets remain untested; their separate Python environments passed the relevant tests.

