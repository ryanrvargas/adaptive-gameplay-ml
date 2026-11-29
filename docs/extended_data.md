# Getting more gameplay and ad-reward data

We finished our first model. Now I want to get closer to the reason I picked this project in the first place: seeing whether we can predict how someone plays a game and whether they are likely to earn an ad reward.

## What we are trying to predict

| Target | What we know before prediction | What we predict |
| --- | --- | --- |
| Future ad reward | First 24 hours of activity, sessions, scores, quickplay starts/wins/losses/resets/retries, extra steps and earlier ad rewards | At least one recorded ad_reward event within the next seven days |
| Quickplay outcome | The player's recorded starts, wins, losses, resets and retries strictly before the current attempt | Whether the next matched quickplay outcome is a win or loss |

The first target is **not** the probability a player accepts an ad offer. We don't have rejected offers or actual advertising revenue in this dataset. A reward event also depends on whether a player returns and whether an ad is offered.

For the quickplay table we match a start to the next decisive quickplay event from the same player. It has to be a recorded completion or failure on the same board, strictly later and within one hour. A retry, reset, another start, missing board, tied timestamp or other unresolved case is left unlabeled. We do not count those as losses. We can only predict outcomes for the matched subset; it might not represent all attempts.

The two new CSVs are separate from the completed E04 seven-day retention benchmark. The future reward count, outcome timestamp, match status, target, IDs and timestamps are not features. The original retention test results will not be used to change the original model.

## Get the export

1. Download [flood_it_extended_export.ipynb](../notebooks/flood_it_extended_export.ipynb).
2. Open it in Google Colab and run the first cell. Sign in with the account that owns our existing BigQuery sandbox and enter its project ID.
3. Run the next cell to check estimated scan size. The notebook stops above 25 GiB; check remaining free quota (don't enable billing).
4. Run the export cell and type RUN. It saves both tables and a manifest in `flood_it_extended.zip`.
5. Upload the ZIP to our project chat; keep the player-level data out of GitHub.

The export ran successfully on November 28 after I signed into Colab with the correct Google account. Both queries finished using the existing project.

## Review it before training

From the project root:

```powershell
python -m gameplay_ml.audit_extended data/raw/flood_it_extended.zip
```

This prints aggregate row counts, class balance, quickplay matching statuses and chronological split counts. The reward prediction uses a seven-day label gap; quickplay uses a one-hour gap. For quickplay, a player may have multiple attempts in both earlier and later periods; we will report that overlap and consider an additional player-disjoint test. The audit does not train a model.

## What we found (November 28)

The ZIP passed the integrity and row-count checks. Both SQL statements in the manifest match our repository files. Total estimated scan was 1.285 GiB; the reported billed bytes were 1.286 GiB, well below the 25 GiB cap. These are bytes processed, not a dollar charge. See [the archived audit](experiments/extended_data_audit.json) for the exact counts and export hash.

| Target | Usable rows | Outcome counts | Decision |
| --- | ---: | --- | --- |
| Future ad reward | 3,947 players | 50 positive, 3,897 negative | Put on hold |
| Quickplay outcome | 220,545 attempts (7,581 players) | 129,293 wins, 91,252 losses | Train next |

Only 44 players in the reward training set and six in the test set have a recorded future reward. A model predicting no reward for everyone would be right 99.24% of the time on the test set, but we would learn very little about rewarded ads. We need more positive examples and records of offers and declines to study ad acceptance.

We matched 42.13% of the 523,430 quickplay starts. Most excluded starts were interrupted or restarted (278,921). The rest lack a sufficiently clear outcome within an hour, or have ambiguous timestamps/boards. We will report the coverage rather than assume that an interrupted attempt was a loss. A model trained only on these matched outcomes cannot establish what happens to all attempts or whether changing difficulty causes better engagement.

## Plan for the quickplay experiment (before training)

- Research question: can a player's previous quickplay activity predict whether their next matched attempt is lost? Use `1 - won_attempt` as the positive label. Do not include IDs, timestamps, the outcome, match status or future activity in model features.
- Start with the five strictly earlier event counts: `prior_starts`, `prior_wins`, `prior_failures`, `prior_resets`, `prior_retries`. The loss probability could be a gameplay difficulty signal, but it is not a causal effect or a direct measure of ad willingness.
- Use the chronological split below, reserving the last approximately 20% of matched attempts for the final test. Purge the one-hour gap before each evaluation boundary. Keep timestamp ties together. Use five expanding-window validation folds from the earlier training data, using the archived boundaries. Stop before final testing until we choose and freeze the configurations.
- Compare a class-prior dummy, Logistic Regression, Random Forest and XGBoost. Use mean validation average precision (AP) for loss as the primary selection metric. Report ROC-AUC, precision, recall, F1, Brier score, accuracy and wall time; use 0.5 for threshold-based metrics. Fit preprocessing inside each training fold, set seed 42, choose baseline settings before running, and only tune using validation. Consider AutoGluon or a larger search after timing the CPU baseline.
- Repeated attempts from the same player are expected in a chronological model that adapts to existing players. The test contains 36,079 attempts from 1,599 players seen in training and 8,030 attempts from 1,341 players not seen in training. Report both groups separately at final testing. The latter group means absent from the training rows, not necessarily entirely new to the game. Treat metrics as attempt-weighted, not independent-player observations.

| Split | Attempts | Wins | Losses |
| --- | ---: | ---: | ---: |
| Train | 176,375 | 102,375 | 74,000 |
| Purged gap | 61 | 40 | 21 |
| Test | 44,109 | 26,878 | 17,231 |

The test boundary is September 11, 2018 at 18:48:58.384094 UTC. The five validation folds each have 29,396 attempts; the fitting sizes are 29,335, 58,679, 88,059, 117,493 and 146,901. Both classes are present in every fold. The archived audit records all exact validation boundaries and class counts. These were our checks before training. E05 is now complete; no final test performance has been measured.

## E05 - Quickplay baselines

To repeat the experiment locally using the same ZIP from Colab:

```powershell
python -m pip install -r requirements-quickplay.txt
python -m gameplay_ml.prepare_quickplay data/raw/flood_it_extended.zip
python -m gameplay_ml.train_quickplay
```

Use new output directories if repeating without removing existing files. The preparation script verifies the archived export hash and the split; the training script opens only the earlier training CSV. Model settings and summary metrics are archived under [E05](experiments/E05/). The full protocol was saved before model fitting.

| Model | Mean AP ± SD | ROC-AUC | Accuracy | Precision | Recall | F1 | Brier | Mean fit (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.7059 ± 0.0408 | 0.7813 | 0.7248 | 0.6990 | 0.5404 | 0.5972 | 0.1948 | 0.075 |
| XGBoost | 0.6977 ± 0.0399 | 0.7938 | 0.7200 | 0.6388 | 0.6854 | 0.6589 | 0.1833 | 0.454 |
| Random Forest | 0.6214 ± 0.0741 | 0.7322 | 0.6708 | 0.5707 | 0.6542 | 0.6056 | 0.2062 | 12.517 |
| Dummy | 0.4008 ± 0.0470 | 0.5000 | 0.5911 | 0.0960 | 0.2000 | 0.1297 | 0.2437 | 0.003 |

We can rank future matched losses better than the dummy model using only previous gameplay counts. Logistic Regression leads on AP, but XGBoost has the best F1, ROC-AUC and Brier score. The AP difference is small compared with the variation across folds, so we'll keep both in the comparison. RF took the most time to fit. We will tune on these same folds and leave the final test set alone until we freeze our settings.

## E06 - Tuning on the laptop (prespecified grid)

We'll use a smaller search to keep the runtime reasonable on my computer. The model settings match E05, with these parameters varied:

| Model | Settings searched | Candidates |
| --- | --- | ---: |
| Logistic Regression | C: 0.001, 0.01, 0.1, 1, 10, 100; class weight: none or balanced | 12 |
| Random Forest | 100 trees; original unbounded depth/leaf 1, plus depth 3, 6, 10 and leaf 5 or 15 | 7 |
| XGBoost | 100 trees; depth 2, 3, 6; learning rate 0.03, 0.1, 0.3; min child weight 1 or 5 | 18 |

37 candidates, 185 fits, single CPU, no test predictions. Select by highest mean validation AP (ties keep the first candidate in grid order). Use the local original configuration for the before/after change and also record the archived E05 scores for comparison across platforms. All other settings and package versions stay the same. See the [frozen E06 protocol](experiments/E06/protocol.json) and the README for the commands. See the results below.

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

No existing experiment results are replaced by this export.
