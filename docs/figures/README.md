# Figures for the paper

These figures were generated from the archived E01–E04 aggregate CSVs using `gameplay_ml/plot_results.py`. No model was retrained and no individual user records were used. SVG files are included for publication-quality scaling; the script also produces 300 DPI PNGs for Word.

## Figure 1 — Validation performance before and after tuning

![Before and after tuning](validation_tuning.svg)

Suggested caption: Mean average precision from the same five chronological validation folds, before and after grid search. Error bars are one sample standard deviation across folds (not confidence intervals), and the dashed line marks the mean dummy AP of 0.2884. The labels show absolute AP improvement. Tuning improved Random Forest most (+0.1105), followed by XGBoost (+0.0794); Logistic Regression improved only +0.0021.

## Figure 2 — Validation versus held-out performance

![Validation versus held-out AP](validation_vs_test.svg)

Suggested caption: Mean validation AP versus final test AP for the best configuration of each manual classifier and the AutoGluon procedure. The two dummy lines reflect different return prevalences: 28.8% on average in validation versus 22.4% on the test cohort. AutoGluon used fewer effective fitting rows because of its inner time-aware validation gap. Logistic Regression was selected before the held-out evaluation, although AutoGluon had the highest observed test AP. The test scores are descriptive; they are not a basis for further model selection.

## Figure 3 — Confusion matrices

![Test confusion matrices](test_confusion_matrices.svg)

Suggested caption: Confusion matrices for the four final model procedures at the fixed 0.5 probability threshold on the same 790 held-out players (613 non-returners and 177 returners). Cells display actual counts and percentages within the actual-class row. For example, the validation-selected Logistic Regression correctly identified 54 of 177 returners, while XGBoost identified 71. The relatively high overall accuracy partly reflects the class imbalance.

## Reproduce

Use a separate plotting environment to avoid changing the pinned baseline or AutoML dependencies:

```powershell
py -3.11 -m venv .venv-plots
.\.venv-plots\Scripts\python.exe -m pip install -r requirements-plots.txt
.\.venv-plots\Scripts\python.exe -m gameplay_ml.plot_results
```

Outputs appear under `results/figures/`. Use a new `--output` folder to regenerate without overwriting previous results. The first run used Python 3.12.14, Matplotlib 3.10.8 and NumPy 2.3.5.

## Figure 4 — Quickplay validation tuning

![Quickplay tuning](quickplay_tuning.svg)

Suggested caption: Mean loss AP for the original and tuned configurations in the same five time-ordered E06 validation folds. Error bars are sample SD across folds (not confidence intervals). The dashed line is the E05 dummy AP (0.4008). Random Forest gained 0.1037 AP; XGBoost gained 0.0477 and led the validation comparison.

## Figure 5 — Quickplay validation and test AP

![Quickplay validation versus test](quickplay_validation_vs_test.svg)

Suggested caption: Mean validation AP and held-out AP on 44,109 later matched attempts. The two dummy lines mark the validation and test loss prevalences (40.08% and 39.06%). The two-family AutoGluon procedure is labeled as such because LightGBM was skipped in E07. Tuned XGBoost was selected before observing the test and had the highest observed test AP (0.7012).

## Figure 6 — Quickplay test confusion matrices by player history

![Quickplay subgroup confusion](quickplay_subgroup_confusion.svg)

Suggested caption: Tuned XGBoost predictions at threshold 0.5, grouped by whether a player had appeared in training. Counts and row-normalized percentages are shown. Players absent from training had higher loss recall (70.3% vs 57.3%) but also a higher false-positive rate on wins (36.7% vs 16.4%). AP must be interpreted in light of the different loss prevalence; it does not prove better generalization to absent players.

Reproduce Figures 4–6 with the same plotting environment:

```powershell
.\.venv-plots\Scripts\python.exe -m gameplay_ml.plot_quickplay
```

Outputs appear in `results/quickplay_figures/` as SVG and 300 DPI PNG. The plotting test passed and each PNG was visually reviewed.
