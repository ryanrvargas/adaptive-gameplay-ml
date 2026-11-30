# Experiment notes for the research paper

## Research question

I wanted to see if we could use the way someone plays Flood-It! to predict whether they will come back in the next seven days. This is a starting point for the bigger idea of adapting gameplay and offering rewards.

## Dataset and experimental design

- Source: Google's public, obfuscated [Flood-It! gameplay dataset](https://developers.google.com/analytics/bigquery/app-gaming-demo-dataset).
- 5,700,000 events, 15,175 unique players, 114 days (2018-06-12 to 2018-10-03), 37 event types.
- Eligible retention cohort: 3,947 distinct players with observed first_open and enough follow-up. One row per player. 1,076 returned (27.26%); 2,871 did not.
- Features: counts of total events, sessions, regular level starts, regular level ends and score submissions in the first 24 hours. The initial features do not include quickplay-specific events, IDs, timestamps, or future activity.
- Target: recorded session_start in the seven days beginning after the initial 24-hour window, binary 0/1.
- Chronological first experiment: 2,795 training players; 790 final test players; 362 excluded at the boundary because their label windows overlap the first test prediction. Five expanding validation folds within training, each with a seven-day gap between the training prediction times and validation prediction times.
- Source ZIP SHA-256: `474e7ed636a5891ace36645fe5d5bc6b593be47b8f3abaef26ef9eee7ed67c79`.

## E01 - Untuned model comparison (T08)

Status: **Completed and verified on Ryan's Windows laptop (2026-11-28).**

What we wanted to find out: does the way someone plays in the first 24 hours tell us more than just the overall return rate? To test this, we compared three models to a dummy classifier without assuming which one would do best.

| Model | Starting configuration |
| --- | --- |
| Dummy | Prior probability; predicts the more common class at threshold 0.5 |
| Logistic Regression | StandardScaler fitted separately in each training fold, C=1, lbfgs, max_iter=1000 |
| Random Forest | 100 trees; otherwise library defaults |
| XGBoost | 100 trees, max_depth=6, learning_rate=0.3, binary:logistic, hist tree method, logloss evaluation |
 
Random seed 42 for the three trained algorithms; one CPU thread per fit. Python package versions are specified for the starting environment in requirements-baselines.txt; actual Python, operating system, package versions, input hashes, fold assignments by index range, and per-model settings are recorded by the script. We will pin the full environment for the final reproducibility package.

We used mean average precision (AP) across all five validation folds to pick our models. AP summarizes precision as recall increases; it is not the same as trapezoidal PR-AUC. A model with no ranking ability would have an AP equal to the proportion of positive examples. Report mean and sample standard deviation, ROC-AUC, accuracy, balanced accuracy, precision, recall, F1, Brier score and training time. Classification metrics use 0.5 as the probability threshold before tuning. Brier score measures squared probability error (lower is better).

Keep the 790 test players out of all training, preprocessing, model selection and hyperparameter tuning. The first script does not open the test CSV. Synthetic tests are strictly separated from real results.

Results: five-fold chronological validation, not final test performance. The aggregate output files are archived in [E01](experiments/E01/).

| Model | Mean AP ± SD | ROC-AUC | Accuracy | Precision | Recall | F1 | Brier | Mean fit (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.5793 ± 0.0514 | 0.7407 | 0.7579 | 0.6902 | 0.2866 | 0.4044 | 0.1720 | 0.0038 |
| XGBoost | 0.4921 ± 0.0433 | 0.6823 | 0.7219 | 0.5210 | 0.4082 | 0.4568 | 0.2057 | 0.0665 |
| Random Forest | 0.4664 ± 0.0394 | 0.6861 | 0.7082 | 0.4898 | 0.4299 | 0.4565 | 0.2017 | 0.1614 |
| Dummy | 0.2884 ± 0.0413 | 0.5000 | 0.7116 | 0.0000 | 0.0000 | 0.0000 | 0.2058 | 0.0003 |

The source ZIP and train CSV hashes match our verified split; all 20 fold rows, fold sizes, return rates, means and sample standard deviations check out. Environment: Python 3.11.9, NumPy 2.2.6, SciPy 1.17.1, scikit-learn 1.7.2, XGBoost 3.0.5, threadpoolctl 3.8.0, Windows, one CPU thread per fit. Total model fit time was 1.160 seconds, excluding data loading and evaluation.

What we found: Logistic Regression did best in all five folds by AP. It improved AP by 0.2909 over the dummy and had the lowest Brier score. XGBoost and Random Forest had better F1 at threshold 0.5; Logistic Regression only detected 28.7% of actual returners at that threshold. This gave us a reason to tune the models and look at how the threshold affects precision and recall. The predictions don't tell us whether changing the game would cause better retention. At this point we had not used the final test set.

Run from the project repository with Python:

```sh
python -m pip install -r requirements-baselines.txt
python -m unittest discover -s tests -v
python -m gameplay_ml.prepare_retention path/to/flood_it_audit.zip
python -m gameplay_ml.train_baselines
```

Or download and run [retention_baselines.ipynb](../notebooks/retention_baselines.ipynb) in Colab with the exported ZIP. Output: fold_metrics.csv, model_comparison.csv, experiment.json. The notebook packages just those aggregate files into retention_baseline_results.zip.

## E02 - Hyperparameter search (T09)

Status: **Completed and verified (2026-11-28).**

We used scikit-learn's GridSearchCV with the same five time-ordered folds (including the seven-day gaps) and the same models from E01. All 72 configurations were evaluated (360 total fits), including each untuned baseline. Scored using the same average precision, ROC-AUC, accuracy, balanced accuracy, precision, recall, F1 and Brier score functions as E01, with threshold 0.5. For each model, we picked the setting with the highest mean validation AP. If two settings tied, we used the first in grid order. We didn't refit or load the test data. Searching many settings on the same folds can make the validation scores look better than they really are.

| Model | Grid | Configurations |
| --- | --- | ---: |
| Logistic Regression | C = 0.001, 0.01, 0.1, 1, 10, 100; class_weight = None, balanced | 12 |
| Random Forest | n_estimators = 100, 200; max_depth = None, 3, 6, 10; min_samples_leaf = 1, 5, 15 | 24 |
| XGBoost | n_estimators = 100, 200; max_depth = 2, 3, 6; learning_rate = 0.03, 0.1, 0.3; min_child_weight = 1, 5 | 36 |

| Model | E01 AP | E02 AP ± SD | AP change | ROC-AUC | Accuracy | Precision | Recall | F1 | Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.5793 | 0.5814 ± 0.0552 | +0.0021 | 0.7427 | 0.7579 | 0.6940 | 0.2835 | 0.4017 | 0.1719 |
| Random Forest | 0.4664 | 0.5769 ± 0.0584 | +0.1105 | 0.7556 | 0.7622 | 0.6354 | 0.3976 | 0.4890 | 0.1680 |
| XGBoost | 0.4921 | 0.5715 ± 0.0504 | +0.0794 | 0.7475 | 0.7648 | 0.6539 | 0.3741 | 0.4756 | 0.1689 |

| Model | Selected parameters | Search wall time (s) |
| --- | --- | ---: |
| Logistic Regression | C=0.1, class_weight=None | 0.644 |
| Random Forest | 100 trees, max_depth=3, min_samples_leaf=1 | 31.014 |
| XGBoost | 100 trees, max_depth=2, learning_rate=0.03, min_child_weight=1 | 5.956 |

E01 was run on Ryan's Windows laptop (Python 3.11.9). E02 ran on Linux (Python 3.12.14) after creating an isolated environment with the same recorded NumPy, SciPy, scikit-learn, XGBoost and threadpoolctl versions. All three original hyperparameter configurations reproduced the E01 mean AP scores exactly. Total search wall time was 37.614 seconds, not directly comparable with E01 fit-only timing. No HPC job needed for this search.

Logistic Regression was still ahead by AP, but only by 0.0044 compared to Random Forest. The variation between folds was much larger than that, so we couldn't call one the clear winner. Both tree models did much better when we limited their depth. That could mean we reduced overfitting, but the validation results alone don't prove it. Random Forest has the best tuned F1, ROC-AUC and Brier score at the fixed threshold; XGBoost has the highest accuracy. Continue to select by AP, which was set before training. At this point we had not tested the models on the final test set.

All 8 unit tests passed (including synthetic tests for the baseline and tuning). Independently checked 360 unique candidate/fold rows, 72 means and sample SDs for every metric, best AP selection, source/training hashes, folds and the original E01 scores. The aggregate output is archived in [E02](experiments/E02/). No player-level data committed.

To reproduce from the original repo and prepared split:

```sh
python -m gameplay_ml.tune_retention
```

Outputs: candidate_metrics.csv, fold_metrics.csv, tuned_comparison.csv and experiment.json in results/retention_tuning/. Existing results are not overwritten; use --output with a new folder to rerun.


## E03 - AutoML comparison (T10)

Status: **Validation completed and verified (2026-11-28).** The final test results are in E04 below.

AutoGluon TabularPredictor 1.5.0 used an explicit six-model CPU portfolio: linear model, Random Forest, Extra Trees, LightGBM, CatBoost and XGBoost. The five outer folds, source/training hashes, features, target, primary AP metric, seed and fixed 0.5 threshold match E01/E02. AutoGluon selected model/ensemble weights exclusively with an inner chronological 20% holdout and seven-day purge within each outer training block. Bagging, stacking and automatic threshold calibration were disabled. The chosen ensemble and its components were refitted on the inner fit and tuning sets. Outer evaluation rows were never used by AutoGluon for selection.

| Outer fold | Eligible training | Inner fit | Inner holdout | Inner gap | Refitted component sample count | Outer AP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 357 | 114 | 72 | 171 | 186 | 0.4985 |
| 2 | 663 | 383 | 133 | 147 | 516 | 0.6408 |
| 3 | 1146 | 647 | 230 | 269 | 877 | 0.5396 |
| 4 | 1448 | 911 | 290 | 247 | 1201 | 0.5710 |
| 5 | 2073 | 1303 | 415 | 355 | 1718 | 0.5120 |

The first run attempted to restore gap rows after selection using refit_full(train_data_extra=...). Model metadata showed that AutoGluon 1.5.0 did not use the extra rows. Removed that argument, explicitly checked each refitted component's sample count and repeated the experiment. Every AP score reproduced exactly. This means AutoGluon had fewer fitting rows than the manually tuned models; the comparison is on identical outer validation populations but different effective training sizes, a limitation for the report.

| Model | Mean AP ± sample SD | ROC-AUC | Accuracy | Precision | Recall | F1 | Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression (tuned) | 0.5814 ± 0.0552 | 0.7427 | 0.7579 | 0.6940 | 0.2835 | 0.4017 | 0.1719 |
| Random Forest (tuned) | 0.5769 ± 0.0584 | 0.7556 | 0.7622 | 0.6354 | 0.3976 | 0.4890 | 0.1680 |
| XGBoost (tuned) | 0.5715 ± 0.0504 | 0.7475 | 0.7648 | 0.6539 | 0.3741 | 0.4756 | 0.1689 |
| AutoGluon | 0.5524 ± 0.0567 | 0.7395 | 0.7494 | 0.6406 | 0.2869 | 0.3914 | 0.1740 |

AutoGluon picked a weighted ensemble in all five folds. Its mean AP was lower than the three models we tuned ourselves. That doesn't mean AutoGluon is worse in general. We were working with one small dataset, and AutoGluon had fewer rows to train on. Total measured fit and refit time was 12.68 seconds, excluding installation and other overhead. No GPU/PyTorch was required: AutoGluon emitted optional GPU-detection warnings, but all six CPU model families trained. scikit-learn also adjusted the quantile preprocessing sample count automatically for small folds.

Executed in a separate Linux Python 3.12.14 environment; pinned AutoGluon and key dependency versions in requirements-automl.txt. The environment differs from E01/E02 because AG requires SciPy <1.17. The full metadata, fold scores and means are archived in [E03](experiments/E03/). Ten tests passed. Recomputed all aggregate means and SDs, verified the five actual refit component row counts and repeated AP scores. We had not made test predictions during E03.

References: [AutoGluon 1.5 fit documentation](https://auto.gluon.ai/1.5/api/autogluon.tabular.TabularPredictor.fit.html), [refit_full documentation](https://auto.gluon.ai/1.5/api/autogluon.tabular.TabularPredictor.refit_full.html).

Reproducibility follow-up: a clean Windows installation initially lacked typing_extensions, causing import failure before training. Pinning typing_extensions==4.16.0 resolved the missing dependency in a completely isolated Linux verification environment; pip check passed, and all five AP scores reproduced exactly. Windows rerun completed; LightGBM skipped in all five folds after low-memory warnings. Console-reported mean AP was 0.5494, not an exact six-family replication. We retain the verified Linux run as the formal E03 result.

## E04 - Final held-out evaluation (T10b)

**Completed and verified (2026-11-28).** The protocol was committed before computing scores; [protocol and aggregate results](experiments/E04/) include the original source and train hashes, fixed search-selected configurations, 0.5 threshold, software versions, test hash and metrics. The primary model selected on validation AP is tuned Logistic Regression. All seven manual variants and the AutoGluon procedure were evaluated once on the same later cohort of 790 players (177 returned; 613 did not). The manual fits use 2,795 rows. AutoGluon refits on 2,529 rows after excluding its 266-row inner gap; all six model families trained and the weighted ensemble was selected using only the inner holdout.

| Model | Test AP | ROC-AUC | Accuracy | Precision | Recall | F1 | Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dummy | 0.2241 | 0.5000 | 0.7759 | 0.0000 | 0.0000 | 0.0000 | 0.1786 |
| Logistic Regression (untuned) | 0.4510 | 0.7128 | 0.7962 | 0.5851 | 0.3107 | 0.4059 | 0.1581 |
| Logistic Regression (tuned; validation-selected) | 0.4536 | 0.7133 | 0.7975 | 0.5934 | 0.3051 | 0.4030 | 0.1577 |
| Random Forest (untuned) | 0.3818 | 0.6844 | 0.7532 | 0.4477 | 0.4350 | 0.4413 | 0.1782 |
| Random Forest (tuned) | 0.4704 | 0.7368 | 0.7848 | 0.5280 | 0.3729 | 0.4371 | 0.1534 |
| XGBoost (untuned) | 0.4322 | 0.6909 | 0.7608 | 0.4577 | 0.3672 | 0.4075 | 0.1743 |
| XGBoost (tuned) | 0.4671 | 0.7398 | 0.7899 | 0.5420 | 0.4011 | 0.4610 | 0.1530 |
| AutoGluon | 0.4763 | 0.7378 | 0.7899 | 0.5455 | 0.3729 | 0.4430 | 0.1535 |

What was interesting is that AutoGluon had the highest test AP (0.4763), XGBoost had the highest ROC-AUC and F1, and Logistic Regression had the highest accuracy. We still keep the tuned Logistic Regression as the model we picked during validation. We don't want to pick a new winner or tune the models based on the test results. Test return prevalence is 22.4%, lower than the mean validation prevalence of 28.8%, which may partly explain the lower AP. All tuned variants improved test AP over their respective untuned variants. The narrow differences and lack of independent external dataset limit generalization. No further tuning on the held-out test set.


## Figures for the report (T11)

The three [reproducible figures and captions](figures/README.md) cover tuning gains, validation versus held-out AP, and fixed-threshold confusion matrices. For a five-page report, prioritize Figures 1 and 2; use Figure 3 or the confusion-matrix counts if space permits. Error bars in Figure 1 represent one sample SD across the five validation folds, not confidence intervals. All images are derived solely from the archived E01–E04 aggregate metrics.

## Next experiment — gameplay and ad rewards (T11a)

I want to get closer to the original idea behind this project. The retention experiment is finished, so we're keeping those results as they are. We made [a new export](extended_data.md) for two separate targets: future recorded ad rewards and matched quickplay wins or losses. The live export and audit are complete. The observed reward cohort has just 50 positive players (six in the test set), so we're putting the reward target on hold. Of 523,430 quickplay starts, 220,545 (42.13%) matched a clear win or loss; the rest are not automatically losses. We cannot predict actual ad acceptance or revenue using just reward events.

## E05 - Quickplay loss prediction

This is a separate experiment, not a change to our retention models. We want to see if the player's previous gameplay tells us anything about their next attempt. We have 220,545 matched wins/losses across 7,581 players. The five features are previous counts of starts, wins, failures, resets and retries. The positive label is a recorded loss. We reserved 44,109 attempts for testing, removed 61 in the one-hour gap, and used 176,375 attempts for training. The five expanding validation folds are purged by one hour; each has 29,396 validation attempts.

The four baseline settings match E01, with the positive class now meaning a loss. The protocol was frozen before training, including the source/split hashes and model settings. One CPU thread and seed 42. See [E05](experiments/E05/) for all fold metrics.

| Model | Mean AP ± SD | ROC-AUC | Accuracy | Precision | Recall | F1 | Brier | Mean fit (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.7059 ± 0.0408 | 0.7813 | 0.7248 | 0.6990 | 0.5404 | 0.5972 | 0.1948 | 0.075 |
| XGBoost | 0.6977 ± 0.0399 | 0.7938 | 0.7200 | 0.6388 | 0.6854 | 0.6589 | 0.1833 | 0.454 |
| Random Forest | 0.6214 ± 0.0741 | 0.7322 | 0.6708 | 0.5707 | 0.6542 | 0.6056 | 0.2062 | 12.517 |
| Dummy | 0.4008 ± 0.0470 | 0.5000 | 0.5911 | 0.0960 | 0.2000 | 0.1297 | 0.2437 | 0.003 |

LR has the highest observed mean AP, about 0.3051 above the dummy loss-rate baseline. XGBoost is close, with better discrimination by ROC-AUC, higher recall and F1 at 0.5 and lower probability error (Brier). Do not say 70.59% accuracy: AP and accuracy are different metrics. We still need tuning and held-out testing. The folds are correlated because they expand in time, and players can have multiple attempts, so SDs are descriptive. At final testing, report performance on attempts from players seen versus absent in training. We can't say a predicted loss probability tells us the causal effect of changing game difficulty.

The 20 fits took 69.6 seconds overall; RF dominated training time. A parallel RF search could benefit from the HPC, but we should measure it and use the same settings in any comparison.

## E06 - Hyperparameter search

We decided to use my laptop instead of the HPC for now. The protocol is saved in [E06](experiments/E06/protocol.json) before we start the search. We have 37 configurations: 12 LR, seven RF and 18 XGBoost, with 185 fits using the same five folds, seed 42, one CPU thread and matching library versions. Limit Random Forest to the original setting and six shallow settings because it was the slowest in E05. The original configuration is included in each grid so we can measure tuning gains on Windows without confusing platform differences with improvements. The final test remains unused. The Windows run reproduced E05 to four decimals, completed all 185 fits and passed verification.

## E06 - Results from Windows

| Model | Original AP | Tuned AP ± SD | AP change | ROC-AUC | Accuracy | Precision | Recall | F1 | Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| XGBoost | 0.6977 | 0.7454 ± 0.0518 | +0.0477 | 0.8184 | 0.7392 | 0.6799 | 0.6492 | 0.6588 | 0.1688 |
| Random Forest | 0.6214 | 0.7252 ± 0.0573 | +0.1037 | 0.8079 | 0.7272 | 0.6576 | 0.6606 | 0.6548 | 0.1748 |
| Logistic Regression | 0.7059 | 0.7059 ± 0.0408 | +0.000003 | 0.7813 | 0.7248 | 0.6990 | 0.5405 | 0.5972 | 0.1948 |

XGBoost moved into first place on mean validation AP, and Random Forest had the largest gain. Logistic Regression barely changed. XGBoost with just depth 2, 100 trees, learning rate 0.1 and min child weight 1 was the best setting. Random Forest used 100 trees with depth 10 and minimum leaf size 15. Logistic Regression used C=100, without class weighting; the gain was negligible. Limiting tree depth/leaf complexity appears useful on these folds. We cannot conclude that the differences generalize until final testing. Tuned XGBoost has lower recall at the fixed 0.5 threshold than its untuned version, even though AP and Brier improved. No final test results yet.

The Windows run took 559.6 seconds. Search time was 43.1 s for LR, 453.6 s for RF and 54.0 s for XGBoost. No HPC required. The exact candidate and fold scores are in [E06](experiments/E06/).

## E07 - Smaller AutoGluon comparison (before running)

Same five outer folds and loss AP metric. Use an independent fixed portfolio: LR, LightGBM (100 boost rounds), XGBoost (100 trees, depth 3, learning rate 0.1). For each outer fold, the last approximately 20% of outer training is the inner tuning block, with a one-hour purge. AutoGluon selects/weights models on inner tuning only, then refits its selected model or ensemble components on the inner fit and tune rows (not the gap). There is no bagging, stacking or GPU; memory guards stay on. Record actual trained families and stop if fewer than two train. If some are missing, don't present it as a complete three-family comparison. Manual models use all outer training rows; AutoGluon uses fewer rows because of the inner purge. See [E07 protocol](experiments/E07/protocol.json). Two tests passed using synthetic data only. See the actual results below.

## E07 - AutoGluon results

E07 used the same outer folds and the earlier inner split with a one-hour purge. All five folds finished in 13.3 seconds on Windows. LightGBM was skipped each time, so only LR and XGBoost actually trained; the aggregate export does not establish the cause of the skip. The inner weighted ensemble selected just LR for the first three refits and both families for the last two. We verified the inner/refit counts, exact fold scores, package versions, hashes and summary arithmetic. The effective two-family AutoGluon method had mean AP 0.7364 (SD 0.0577), slightly behind tuned XGBoost (0.7454). We will not call this a full three-family experiment or try to fix it by changing selection after seeing test outcomes.

| Model (validation) | Mean AP ± SD | ROC-AUC | Accuracy | Recall | F1 | Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| XGBoost (tuned) | 0.7454 ± 0.0518 | 0.8184 | 0.7392 | 0.6492 | 0.6588 | 0.1688 |
| AutoGluon (two families) | 0.7364 ± 0.0577 | 0.8115 | 0.7333 | 0.5653 | 0.6116 | 0.1805 |
| Random Forest (tuned) | 0.7252 ± 0.0573 | 0.8079 | 0.7272 | 0.6606 | 0.6548 | 0.1748 |
| Logistic Regression (tuned) | 0.7059 ± 0.0408 | 0.7813 | 0.7248 | 0.5405 | 0.5972 | 0.1948 |

## E08 - Final evaluation plan (frozen before testing)

E08: choose tuned XGBoost based on validation AP before opening the final test. Freeze the dummy, untuned and tuned LR/RF/XGBoost and the effective two-family AutoGluon settings. Refit the manual models on all 176,375 earlier attempts. AutoGluon uses 141,048 inner fit rows, 35,275 inner tuning rows and excludes 52 gap rows; its selected component refits use 176,323 rows. Test prediction once for each model, threshold 0.5, with overall and subgroup metrics (36,079 attempts from players seen in training and 8,030 from players absent in training), plus confusion matrix counts. Both groups include wins and losses. Do not use any test result to change the selected model or threshold.

The exact settings, input hashes, group counts and package versions are in [the E08 protocol](experiments/E08/protocol.json). Synthetic tests passed and real data hashes and group counts were verified. Final metrics are recorded below.

## E08 - Final holdout results

Both final evaluations are complete. We held the selected settings fixed. The later test contains 44,109 matched attempts from 2,940 players (26,878 wins, 17,231 losses). The manual models trained on 176,375 rows; AutoGluon refitted its selected component using 176,323 rows. Both result ZIPs passed verification and are archived in [E08](experiments/E08/).

| Model | Test AP | ROC-AUC | Accuracy | Precision | Recall | F1 | Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dummy | 0.3906 | 0.5000 | 0.6094 | 0.0000 | 0.0000 | 0.0000 | 0.2389 |
| Logistic Regression (untuned) | 0.6556 | 0.7557 | 0.6810 | 0.7136 | 0.3065 | 0.4288 | 0.2105 |
| Logistic Regression (tuned) | 0.6556 | 0.7557 | 0.6811 | 0.7138 | 0.3067 | 0.4290 | 0.2105 |
| Random Forest (untuned) | 0.6261 | 0.7348 | 0.6876 | 0.6048 | 0.5781 | 0.5911 | 0.2037 |
| Random Forest (tuned) | 0.6909 | 0.7835 | 0.7181 | 0.6606 | 0.5726 | 0.6135 | 0.1832 |
| XGBoost (untuned) | 0.6860 | 0.7814 | 0.7096 | 0.6537 | 0.5455 | 0.5947 | 0.1840 |
| XGBoost (tuned; validation-selected) | 0.7012 | 0.7968 | 0.7244 | 0.6623 | 0.6009 | 0.6301 | 0.1780 |
| AutoGluon (two families) | 0.6889 | 0.7887 | 0.7238 | 0.6938 | 0.5246 | 0.5974 | 0.1880 |

The tuned XGBoost we picked before testing ranked first in test AP, ROC-AUC, accuracy, F1 and Brier score. It beat the dummy AP by 0.3105. Tuning improved test AP for Random Forest (+0.0648) and XGBoost (+0.0151); LR was effectively unchanged. At 0.5, XGBoost correctly predicted 10,354 losses and 21,598 wins; it missed 6,877 losses and incorrectly flagged 5,280 wins as losses. This is useful predictive signal, not a perfect difficulty decision. Test AP was lower than validation for all four tuned/AutoML procedures; temporal shifts and selection on validation are possible reasons, not proven causes. AutoGluon trained both frozen families in E08 but its chosen refit ensemble only contained LinearModel; the inner gap removed 52 rows.

### Seen versus absent players

| Tuned XGBoost group | Attempts | Loss rate | AP | ROC-AUC | Accuracy | Recall | Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All | 44,109 | 39.1% | 0.7012 | 0.7968 | 72.44% | 60.09% | 0.1780 |
| Seen in training | 36,079 | 37.4% | 0.6963 | 0.8049 | 73.75% | 57.28% | 0.1729 |
| Absent from training | 8,030 | 46.4% | 0.7074 | 0.7452 | 66.55% | 70.28% | 0.2013 |

The absent-player group had higher loss prevalence and higher AP but lower ROC-AUC, accuracy and worse Brier score than the seen-player group. AP depends on class prevalence, so the higher raw AP does not mean the model generalizes better to absent players. At threshold 0.5, it identifies a higher proportion of losses in that group but also incorrectly predicts losses for 36.7% of wins versus 16.4% for seen players. The groups are defined by the presence of player IDs in training, not by game-install status. Repeated attempts mean metrics are attempt-weighted, not independent-player evidence.

## Quickplay figures for the paper

See [the figures and captions](figures/README.md), including tuning gains, validation versus final AP, and two subgroup confusion matrices. We generated them from the archived aggregates without new model fitting. The final test is now used; do not tune on it.

## Color Shift - practical demo

We made a small flood puzzle that uses the actual frozen E08 XGBoost classifier. At the beginning of a round, the model gets the previous five event counts and returns a recorded-loss score. The demo shows those inputs and suggests an easier mode (+6 moves) if the score is at least 0.5. The player chooses the mode; it doesn't force a change or use the current attempt's outcome in the prediction. Resets do not count as losses. The suggestion is a proof of concept and not a measured improvement. The custom game has different boards, rules and player behavior from Flood-It, so we can't claim E08's accuracy carries over to the game. No ads, purchases or actual revenue measurement. Details and tests are in [the demo notes](demo.md). Ryan reports playing about 15 rounds on Windows before per-round logging was enabled. We added local CSV logging for later testing: the score, pre-attempt inputs, choice, move limit/usage, timestamps, outcome and anonymous session/board IDs. Six tests passed. The initial rounds have no recoverable individual records. Any future logged single-player rounds are descriptive only, not causal evidence.

## Logged gameplay pilot

| Mode selected | Rounds | Wins | Losses | Win rate | Mean model loss score |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standard (12 moves) | 7 | 0 | 7 | 0% | 0.4434 |
| Practice (18 moves) | 7 | 7 | 0 | 100% | 0.5176 |
| Total | 14 | 7 | 7 | 50% | 0.4805 |

The uploaded CSV contains 14 finished rounds (not the approximate 15 initially reported), all from one session and on 14 distinct boards. All 14 followed the model's recommended mode. No resets, retries, or abandoned rounds were recorded. All seven Practice wins used more than 12 moves (13–17), so that same sequence would have run out of moves under the Standard cap. Scores ranged from 0.3092 to 0.5378. All high-score rounds were played in Practice and won, while all low-score rounds were played in Standard and lost. This gives zero agreement if we mechanically label predictions using 0.5, but is not a model accuracy test: the displayed score determined the recommendation and the player accepted it, so the difficulty policy changed the observed outcome. The two groups are not randomized, use different boards and move limits, and come from one player with repeated attempts. We cannot conclude a causal improvement or calibration on Color Shift, nor infer ad or revenue outcomes.

All 14 prediction scores reproduced within 1e-6 using only the original frozen E08 training data and settings. The raw CSV stays local; [the aggregate report](experiments/demo_pilot.json) is archived. To check a local CSV:

```powershell
python -m gameplay_ml.audit_demo_log results/gameplay_log.csv
```

Two synthetic audit tests passed. The game and its logging are verified on the laptop. This pilot is a functional demonstration, not an effectiveness study.

## Expanded Color Shift demonstration (T16d)

After the first demo pilot, I wanted the actual game to show the project's other ideas. I added the frozen E04 Logistic Regression retention score alongside the E08 XGBoost loss score. The game maps its own event counts to the first-day retention features. Scores are provisional before the first 24 hours are complete. The anonymous local profile records a later session in the following seven-day window. This is an integration demo, not evidence that the model transfers to the custom game.

I also added optional simulated ads: three extra moves when the move budget is exhausted and 50 bonus points after a win. The offers follow fixed gameplay rules and players choose whether to accept or decline. The offer events record the pre-offer prediction scores, features, context, explicit decisions and completions; the separate round log records the effective move budget and result. No real ad network or revenue is involved. The original data did not contain explicit offer/decline labels, so we did not train an ad acceptance classifier. These logs establish a collection method for a future study, not a new validated model or causal test.

Both models were rebuilt from training data only; nine demo unit tests, JavaScript syntax and a local HTTP smoke test passed. No holdout predictions or E01-E08 result changes. The original 14-round pilot predates this expansion and should not be combined with reward-enabled sessions. The Windows expanded-game smoke test is pending.

## Reproducibility and container verification

From a separate clean copy of the GitHub source, rebuilt both splits using the exact original export ZIPs. All four train/test hashes matched. E01 and E05 validation metrics reproduced (max E01 discrepancy 1.36e-9 Brier; E05 exact), with no final-test predictions. All 35 tests passed in the Linux AutoGluon environment. The frozen demo model was rebuilt using training data only. On Windows, the manual Docker image built successfully in 115.6 s, installed the pinned packages, and ran 28 applicable tests (seven optional skips). Python 3.11.18 inside the container reproduced both splits and E01 validation. Separate AutoGluon/plot Docker images were not tested, though their Python workflows were verified. No HPC was needed. See [the archived report](experiments/reproducibility_check.json) and [instructions](reproducibility.md).

## Limitations and interpretation

- The event sample is obfuscated, from 2018, and limited to one game. It is not necessarily representative of current games.
- The cohort includes observed new-player first_open events with enough follow-up; it excludes other players.
- A session_start is a recorded return, not proof that every gameplay visit is logged.
- The inventory contains 1,912 reward events from 354 players, but not a recorded set of offer/decline events or advertising revenue. Reward occurrence is not acceptance probability or money earned.
- The 27 purchase events are too sparse to prioritize a reliable purchase model.
- A predictive model does not establish whether changing difficulty or offering an ad causes higher retention. A controlled experiment would be required.

## HPC plan

E01 is small enough for CPU training. Measure the runtime first, then check UNCW's supported Python modules, SLURM allocation and package setup for larger tuning and AutoML experiments. Record allocated CPUs, memory, elapsed time, software versions, job status and comparisons against local results. Do not assume HPC improves performance until measured.

## Report structure

Use the professor's five-page report format: introduction, dataset description, experimental setup, results (with plots and before/after comparisons), separate code and reproducibility instructions. Keep this file as a detailed record that we can draw from when writing the report.
