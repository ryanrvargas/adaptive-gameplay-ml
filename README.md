# Adaptive Gameplay and Monetization Using Machine Learning

This is my final project for CSC 475/592. I want to see how we can use machine learning to predict how someone will play a game, whether they will come back and if they will watch a rewarded ad. If we have time, I also want to look at predicting in-game purchases.

## Current status

- [x] Project proposal and repository structure
- [x] Go through the Flood-It! dataset and see what we can predict
- [x] Prepare the retention training and testing table
- [x] Train baseline models
- [x] Tune hyperparameters and compare with the baseline
- [x] Compare with AutoGluon on five chronological validation folds
- [x] Evaluate on the untouched test set
- [x] Audit extended quickplay and future reward labels
- [x] Train quickplay baseline models on the five validation folds (E05)
- [x] Tune and evaluate the quickplay loss model (E06–E08)
- [x] Verify the Python reproducibility workflow from a clean source copy
- [x] Verify the manual Docker build/runtime on Windows with WSL 2
- [ ] Write the final report
- [x] Build and verify Color Shift demo and logged gameplay pilot
- [x] Expand Color Shift with retention, rewarded-ad simulations and offer logging
- [ ] Verify the expanded game on my laptop before writing the report
- [ ] Optional: extend to purchase probability and future spending

## Getting started

Use Python 3.11 and the pinned environments. [Reproduce the project](docs/reproducibility.md) provides the exact input hashes, fresh environment commands, verification script, Docker targets and training-only demo rebuild instructions. The original export ZIPs must be available locally for exact experiment reproduction.

The easiest way to get the data is to use [the Colab export notebook](notebooks/flood_it_export.ipynb). It runs the four initial SQL queries and gives us a ZIP of the CSVs and query details. See the data audit instructions for the Google Cloud setup.

1. Follow [the data audit instructions](docs/data_audit.md) to get into BigQuery, run the inventory queries and check what we can predict.
2. Once we have the inventory, check the candidate retention table and decide which target to start with.
3. If we export event rows to `data/raw/events.csv` with `user_pseudo_id`, `event_timestamp` and `event_name`, we can run the Python audit from the repository root:

```sh
python -m gameplay_ml.audit data/raw/events.csv
```

Or use Docker:

```sh
docker build --target manual -t adaptive-gameplay-ml:manual .
docker run --rm -v "$(pwd)/data:/app/data:ro" adaptive-gameplay-ml:manual gameplay_ml.audit data/raw/events.csv
```

To prepare the retention data from the exported ZIP, run:

```sh
python -m gameplay_ml.prepare_retention path/to/flood_it_audit.zip
python -m unittest discover -s tests -v
```

This creates `data/processed/retention_split/` with train/test CSVs and a split summary, including five time-ordered validation folds. Use the five feature columns listed in the summary, not the player IDs or timestamps. The script will not overwrite a previous split; specify a new `--output` directory to repeat it. Keep the final test set untouched during tuning.

Our step-by-step plan is in [docs/plan.md](docs/plan.md). The actual data, trained models and generated results are kept locally and ignored by Git.

## Training the first models

Download [the baseline Colab notebook](notebooks/retention_baselines.ipynb) and run it with the original flood_it_audit.zip. It installs dependencies, runs tests and returns a ZIP of aggregate metrics. This notebook does not access BigQuery.

Or, after preparing the split, run these locally:

```sh
python -m pip install -r requirements-baselines.txt
python -m unittest discover -s tests -v
python -m gameplay_ml.train_baselines
```

Results are written to `results/retention_baselines/`. The first real run is complete. Logistic Regression led with mean validation AP 0.5793. The verified aggregate outputs are archived in [docs/experiments/E01/](docs/experiments/E01/). See the experiment notes for interpretation. The final test results are documented separately in E04.

## Hyperparameter tuning

After preparing the split and installing the baseline requirements, run:

```sh
python -m gameplay_ml.tune_retention
```

The 72-configuration grid search uses the same five folds as E01. It writes aggregate outputs to `results/retention_tuning/`; the verified first run is archived in [docs/experiments/E02/](docs/experiments/E02/). Logistic Regression leads at 0.5814 mean AP, with Random Forest (0.5769) and XGBoost (0.5715) close behind. AutoGluon validation and final test evaluation are complete.

## AutoGluon comparison

Use a separate Python virtual environment because AutoGluon depends on different library versions. In Windows PowerShell, run from the repo root:

```powershell
py -3.11 -m venv .venv-automl
.\.venv-automl\Scripts\python.exe -m pip install -r requirements-automl.txt
.\.venv-automl\Scripts\python.exe -m gameplay_ml.train_automl
```

If an earlier installation failed with `ModuleNotFoundError: No module named 'typing_extensions'`, pull the latest changes and rerun the requirements installation in the existing AutoML environment. The corrected requirements were verified in a fresh Linux environment. Optional PyTorch/CUDA detection warnings are expected for this CPU-only portfolio.

The five-fold run writes aggregate metrics and local models under `results/retention_automl/`. The archived [E03 results](docs/experiments/E03/) show mean AP 0.5524. The inner chronological tuning split excludes overlapping label windows, so AutoGluon refit uses fewer rows than the manual models. See the experiment notes. Do not commit the local model directories.

## Final evaluation

E04 is frozen and complete. To reproduce it on the original export and prepared split, use the two environments separately (PowerShell):

```powershell
.\.venv\Scripts\python.exe -m gameplay_ml.evaluate_retention manual data/raw/flood_it_audit.zip
.\.venv-automl\Scripts\python.exe -m gameplay_ml.evaluate_retention automl data/raw/flood_it_audit.zip
```

The manual environment must match the E01/E02 package versions in the frozen protocol. The AutoML environment must have enough free RAM to train all six model families; don't disable memory guards. Outputs are under results/retention_final/. The [archived E04 protocol and metrics](docs/experiments/E04/) are the formal results. The final test set is no longer untouched; do not use it to tune settings or choose another model.

## Figures for the paper

The [figures and captions](docs/figures/README.md) are generated from the archived aggregate results. Use `requirements-plots.txt` in a separate virtual environment and run `python -m gameplay_ml.plot_results` to generate SVG and 300 DPI PNG versions under `results/figures/`. No new data or model training required.

## Getting more gameplay and ad-reward data

Download [the new Colab export notebook](notebooks/flood_it_extended_export.ipynb) and use our existing BigQuery sandbox. It checks the scan size and downloads `flood_it_extended.zip`. See [what we are trying to predict and how to run the audit](docs/extended_data.md). The export passed our audit: 220,545 matched quickplay attempts (42.13% of starts) and only 50 future reward positives. We will focus on quickplay; see the [aggregate audit](docs/experiments/extended_data_audit.json) and the evaluation plan. Keep this data separate from the completed retention experiment.

### Quickplay baseline training

Put the downloaded ZIP in `data/raw/` and run the following from the repository root in the baseline Python environment:

```powershell
python -m pip install -r requirements-quickplay.txt
python -m gameplay_ml.prepare_quickplay data/raw/flood_it_extended.zip
python -m gameplay_ml.train_quickplay
```

E05 finished: Logistic Regression leads in validation AP (0.7059); XGBoost is close (0.6977). See [the E05 archive](docs/experiments/E05/) and [quickplay notes](docs/extended_data.md). The final 44,109 attempts are reserved for later. Don't upload local `data/` or `results/` files to Git.

### Quickplay hyperparameter tuning (E06)

We're running this experiment on my laptop. It checks the same E05 split and compares the original settings with tuned settings using the five validation folds. The final test is not used. Keep `flood_it_extended.zip` in `data/raw/` (the ZIP from Colab, not the first audit ZIP).

In PowerShell with the baseline `.venv` activated, from the repo root:

```powershell
git pull --ff-only
python -m pip install -r requirements-quickplay.txt
python -m unittest discover -s tests -p "test_tune_quickplay.py" -v
if (!(Test-Path data/processed/quickplay_split/split_summary.json)) {
    python -m gameplay_ml.prepare_quickplay data/raw/flood_it_extended.zip
}
python -m gameplay_ml.tune_quickplay
Compress-Archive -Path results/quickplay_tuning/* -DestinationPath results/quickplay_tuning.zip
```

If the quickplay split already exists, skip preparation. If the result directory already exists, use a new `--output` directory rather than overwriting prior runs. Share only `results/quickplay_tuning.zip`; it includes four aggregate result files, not player rows or models. The [E06 protocol and results](docs/experiments/E06/) are archived; the 185 fits finished in 559.6 seconds on Windows.

### Quickplay AutoGluon comparison (E07)

E06 is complete. XGBoost leads at 0.7454 mean validation AP. We'll try a small AutoGluon portfolio on the laptop: Logistic Regression, LightGBM and XGBoost. It uses the same five outer validation folds, an inner chronological 80/20 split with a one-hour gap, a weighted ensemble and a refit on the inner fit and tuning rows. No bags/stacks, no GPU, one CPU thread. The [E07 protocol](docs/experiments/E07/protocol.json) is frozen.

Use the separate AutoGluon Python environment from E03. Close memory-heavy apps first. Run from the repo root in PowerShell:

```powershell
git pull --ff-only
.\.venv-automl\Scripts\python.exe -m pip install -r requirements-automl.txt
.\.venv-automl\Scripts\python.exe -m gameplay_ml.train_quickplay_automl
```

If the environment is missing, create it with `py -3.11 -m venv .venv-automl` before installing. Do not install PyTorch or disable memory guards to suppress the optional warnings. If a fit fails, send the error; don't rerun with the same output folder. Once all five folds finish:

```powershell
Compress-Archive -Path results/quickplay_automl/*.csv,results/quickplay_automl/experiment.json -DestinationPath results/quickplay_automl.zip
```

Upload the ZIP; leave the trained model directories and player data out of GitHub. E07 records any model skipped by AutoGluon so we don't misrepresent a partial run.

### Quickplay final evaluation (E08)

E07 completed with two families (LR and XGBoost); LightGBM was skipped in all five folds. The [E07 archive](docs/experiments/E07/) has the actual portfolio and scores. Tuned XGBoost led validation AP (0.7454), so we've selected it and frozen all model settings in the [E08 protocol](docs/experiments/E08/protocol.json). No test-based selection or tuning.

Run once from the repo root in PowerShell, using both existing environments:

```powershell
git pull --ff-only
.\.venv\Scripts\python.exe -m gameplay_ml.evaluate_quickplay manual data/raw/flood_it_extended.zip
.\.venv-automl\Scripts\python.exe -m gameplay_ml.evaluate_quickplay automl data/raw/flood_it_extended.zip
```

After each command finishes, zip **only** its aggregate results:

```powershell
Compress-Archive -Path results/quickplay_final/manual/*.csv,results/quickplay_final/manual/experiment.json -DestinationPath results/quickplay_final_manual.zip
Compress-Archive -Path results/quickplay_final/automl/*.csv,results/quickplay_final/automl/experiment.json -DestinationPath results/quickplay_final_automl.zip
```

Both E08 evaluations are complete and verified. [Archived E08 results](docs/experiments/E08/) show tuned XGBoost leading with test AP 0.7012, accuracy 72.44% and loss recall 60.09%. The test set has been used; do not tune or choose models based on it. Keep the selected model file in `results/quickplay_final/manual/` for the local demo. No player data or model files belong in Git.

To regenerate the quickplay paper figures using only the archived metrics:

```powershell
python -m pip install -r requirements-plots.txt
python -m gameplay_ml.plot_quickplay
```

Use a separate plotting environment. See [figures and captions](docs/figures/README.md).

## Play the expanded Color Shift demo

Color Shift now demonstrates both trained models: seven-day retention (E04 tuned Logistic Regression) and next-attempt loss (E08 tuned XGBoost). The game suggests Standard or Practice difficulty, gives 100 points for a win, and offers optional simulated rewarded ads for three extra moves at the move limit or 50 bonus points after a win. The offers are fixed by the gameplay situation, not targeted by the model scores.

Stop the old game with Ctrl+C first. From the repo root on Windows with the manual `.venv` activated:

```powershell
git pull --ff-only
python -m pip install -r requirements-quickplay.txt
if (!(Test-Path results/retention_demo_model/experiment.json)) {
    python -m gameplay_ml.demo_retention
}
python -m gameplay_ml.demo
```

The retention rebuild uses the existing E04 training split only. If the split is missing, first run `python -m gameplay_ml.prepare_retention data/raw/flood_it_audit.zip`. Keep the original E08 model in `results/quickplay_final/manual/`; if missing, run `python -m gameplay_ml.build_demo_model` and launch with `--model-dir results/demo_model`. No new holdout evaluation is needed.

Open [http://127.0.0.1:8765](http://127.0.0.1:8765) and use Ctrl+C to stop. The retention score is provisional until 24 hours have passed from the first local profile session. It uses analogous demo event counts, but we have not validated either model on this custom puzzle.

New logs: `results/gameplay_log_v2.csv` (rounds, including rescue moves), `results/reward_offer_log.csv` (offered, accepted, declined, completed, cancelled and abandoned events), and `results/retention_profile.json` (anonymous local profile and first-day counts). The original pilot CSV is kept unchanged. The logs and saved models stay local and are ignored by Git. To play without persistent data, use `--no-log`.

```powershell
python -m gameplay_ml.audit_demo_log results/gameplay_log_v2.csv
python -m gameplay_ml.audit_reward_log results/reward_offer_log.csv
```

We do not have enough labeled ad choices from Flood-It! to train an ad acceptance model. The new offer log collects explicit choices for future research; the three-second ad is only a simulation. No real ads, payment or revenue prediction. [How to play and verification notes](docs/demo.md).

## Keeping track of our work

- [Reproducibility guide](docs/reproducibility.md) - How to rebuild the data, repeat validation and run the container checks without reusing the holdout for selection.

- [TASKS.md](TASKS.md) - What we need to do, by priority, and what's finished or blocked.
- [LOG.md](LOG.md) - What we worked on, problems we ran into and how we handled them.
- [Experiment notes for the paper](docs/experiment_notes.md) - Research question, reproducible method, model settings, metrics, limitations and actual results once available.
- [Using the HPC](docs/hpc.md) - How we plan to use the cluster once we start training and tuning models.

## Structure

| Path | Purpose |
| --- | --- |
| `gameplay_ml/` | Python code for the audit and eventually processing, training and testing the models |
| `sql/` | Queries to look at the data and export it |
| `data/` | Local raw and processed data |
| `results/` | Plots, model results and saved models |
| `docs/` | Project plan, notes on the data and final report |
| `Dockerfile` | Setup to run the code in a container |

The first export has been audited: 5.7 million events from 15,175 players and a candidate retention table of 3,947 players. We will start with seven-day return prediction, then look at gameplay and rewarded ad signals. See the work log for the actual counts and limitations.
