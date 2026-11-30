# Project work log

This is where we keep track of what we did, what got in the way, how we fixed it and what we need to work on next. Keep the real results separate from our practice runs.

## 2026-11-30 - Expanded Color Shift (T16d)

- I realized we were only showing the loss score in the game. We already trained the seven-day retention model in E04, so I added a training-only rebuild using the frozen tuned Logistic Regression settings. The loss score stays on the frozen E08 XGBoost model. Both rebuilt successfully from the original training splits (2,795 players and 176,375 attempts); we did not use the test rows again.
- Added both scores to the webpage. The retention profile tracks first-day events locally and freezes its counts after 24 hours. The displayed estimate is provisional until then, and we have not validated it on this demo game.
- Added 100 points for a win, optional simulated ads for three extra moves at the move limit or 50 extra points after a win. The player chooses accept, decline or cancel. Credit requires completing the three-second simulation; duplicate claims are blocked. Offers are based on the game situation rather than the ML scores.
- Added separate round v2 and reward-offer CSV logs so we can collect genuine accept/decline choices without changing the old pilot. The anonymous retention profile also stays local. Added a reward audit; an abandoned or unanswered offer is not automatically a decline.
- The biggest data issue is still that the Flood-It! export has no explicit offer/decline labels and only 50 positive future reward players. We cannot train or validate an ad acceptance model from that. The ads are simulated and no revenue is measured.
- Nine demo tests passed, JS syntax passed, and the HTTP smoke test successfully served both original models. The updated visual browser test on Windows is still pending. No new holdout evaluation or changes to E01-E08.
- Next: test the new game on my laptop, check both local logs, then write the paper. The earlier Docker run is evidence for the earlier code; rebuild if packaging the new version.

## 2026-11-28 - Manual Docker container verified (T12b)

- Built `adaptive-gameplay-ml:manual` on my Windows laptop using Docker Desktop 4.48.0 and WSL 2. The clean build finished in 115.6 seconds, including installation and pip check; the image uses Python 3.11.18. Base image digest: `sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34`.
- Ran the test suite in the container: 35 discovered, 28 passed, seven skipped because the manual image intentionally omits AutoGluon and plotting dependencies, zero failures. The separate Linux AutoGluon environment already passed all 35 tests.
- Mounted the two original ZIPs read-only and ran `verify_reproducibility`. Both data splits and all four CSV hashes matched exactly, and all 20 E01 validation records reproduced; maximum metric difference 1.36e-9 (Brier). No final holdout predictions, no overwrites, no new model selection.
- Verified the uploaded terminal output against the archived protocol. Saved the aggregate container run and image digest in `docs/experiments/reproducibility_check.json`. Terminal output SHA-256: `c6f9292e4cb1e133662e6ccc32894dee5648cf0037ad68d30571828252f8b853`.
- Reproducibility and the manual Docker workflow are complete. Optional separate AutoML/plot Docker targets have not been built; their Python workflows were already tested. Next: final report and submission ZIP.

## 2026-11-28 - Docker Desktop engine restored (T12b)

- `docker desktop start --timeout 120` started Docker Desktop successfully. Client and Linux server both report Docker Engine 28.5.1; Desktop 4.48.0. WSL 2 is running, including docker-desktop. The startup blocker is resolved.
- Next: build the manual image and check dependencies, tests and the archived data/validation reproduction inside it. Container verification is still pending the actual build/run output.

## 2026-11-28 - Docker Desktop startup blocker (T12b)

- I pulled the latest code on Windows. `docker version` reported the installed Docker client (28.5.1), but the `desktop-linux` engine's named pipe was unavailable. No container build or verification ran yet.
- Next: open Docker Desktop, wait for the engine to start, and rerun `docker version`. When both Client and Server appear, build the manual image and run verification. No need to change project code or reinstall Docker at this point.

## 2026-11-28 - Reproducibility check and container setup (T12)

- Copied all 104 files from the GitHub source tree at c16906c7dd6d13c36e3103b91c82041d8e40046e into a separate clean directory. 92 were byte-identical; the remaining 12 differed only by CRLF line endings. Verified both original source ZIPs, both prepared train/test hashes, all fold counts and the exact chronological split summaries.
- Added `verify_reproducibility.py`. Independently reran all 20 E01 and 20 E05 validation fits using the pinned core package versions. All E05 metrics matched exactly; all E01 metrics matched except a Brier difference of 1.36e-9. No final holdout predictions were generated and archived results remain unchanged.
- Tested the clean copy with the existing Linux Python 3.12.14 environments. Both environments passed pip check. After the new verification test was added, manual suite: 35 tests, 30 passed and five AutoGluon-specific skips; AutoGluon environment: all 35 passed. These are not fresh dependency installs.
- Added `build_demo_model.py` to rebuild the selected frozen XGBoost model from a training-only folder containing no test.csv. Rebuilt from 176,375 rows and loaded the local artifact; the initial prediction matched the pilot within 5.96e-8. This is not a new experiment.
- Consolidated requirements for manual training, pinned joblib/cloudpickle to the versions already observed in my Windows run, and updated the Dockerfile with separate manual, AutoGluon and plotting images. Raw data/model files are excluded from the build context. No Docker/Podman/Apptainer runtime is installed here, so image build and execution are still pending on my computer. Do not claim a successful container run yet.
- Saved the [reproducibility report](docs/experiments/reproducibility_check.json) and [instructions](docs/reproducibility.md). The exact original ZIPs are needed for frozen experiment replay (a fresh export's manifest/hash differs). Next: run the Docker verification if available, then write the final report and package the submission.

## 2026-11-28 - Logged gameplay pilot completed (T16c.2)

- I uploaded the actual local gameplay CSV. The audit found 14 completed rounds from one session, all 14 distinct boards. All timestamps, feature snapshots, recommendation/choice, move counts and outcome labels are consistent. Raw session/board IDs and individual records are left out of GitHub.
- Added `gameplay_ml/audit_demo_log.py` and two tests. The aggregate report is saved in `docs/experiments/demo_pilot.json`. SHA-256 of the input CSV: `6049cf0c913c8d1b5689c6e60f3ef26f4ab33991caa4c23000c75f498e895bb7`.
- Independently reproduced the frozen E08 selected classifier from the exact hashed 176,375-row training split and fixed package versions/settings, without opening test.csv. All 14 logged model scores matched within 1e-6 (maximum absolute difference 5.96e-8). This checks the live model/feature integration, not another holdout or new model selection. No new model saved.

| Mode selected | Rounds | Wins | Losses | Win rate | Mean model loss score |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standard (12 moves) | 7 | 0 | 7 | 0% | 0.4434 |
| Practice (18 moves) | 7 | 7 | 0 | 100% | 0.5176 |
| Total | 14 | 7 | 7 | 50% | 0.4805 |

The uploaded CSV contains 14 finished rounds (not the approximate 15 initially reported), all from one session and on 14 distinct boards. All 14 followed the model's recommended mode. No resets, retries, or abandoned rounds were recorded. All seven Practice wins used more than 12 moves (13–17), so that same sequence would have run out of moves under the Standard cap. Scores ranged from 0.3092 to 0.5378. All high-score rounds were played in Practice and won, while all low-score rounds were played in Standard and lost. This gives zero agreement if we mechanically label predictions using 0.5, but is not a model accuracy test: the displayed score determined the recommendation and the player accepted it, so the difficulty policy changed the observed outcome. The two groups are not randomized, use different boards and move limits, and come from one player with repeated attempts. We cannot conclude a causal improvement or calibration on Color Shift, nor infer ad or revenue outcomes.

- The demo/pilot is complete for our class project. Next: reproducibility and submission/report. No further rounds needed unless we design a separate controlled experiment.

## 2026-11-28 - First gameplay test and persistent logging (T16b/T16c)

- I played about 15 rounds on my laptop with the actual game. The game runs, but the first version only kept in-memory counters; individual round records are not available. Do not invent results or treat the reported 15 rounds as a measured dataset.
- Added `results/gameplay_log.csv`. It appends one row when a round ends (win, loss, reset, or abandonment on normal Ctrl+C shutdown). Each row includes an anonymous session ID, round/board ID, timestamps, duration, the exact five pre-attempt model inputs, loss score, recommendation and choice, move budget/usage, owned tiles and outcome. Resets/abandonment have an empty loss label rather than being counted as losses. A hard shutdown can leave an active round unrecorded.
- Logging is enabled by default and stays on the computer; the UI shows the number of saved rounds and errors. The history resets on restart, but records stay in the file under separate session IDs. No identifying details or actual user IDs are stored. The CSV is ignored by Git.
- Six demo tests passed, including multiple sessions appending to the same file, four outcomes, input snapshots, retry board ID, and rejection of an incompatible CSV header. JavaScript syntax passed. Next: pull the update, restart the local server and play 10 logged rounds, then share the CSV for a descriptive smoke check. This is not a controlled evaluation of the difficulty policy.

## 2026-11-28 - Color Shift gameplay demo (T16)

- Made a small original flood puzzle so we can demonstrate what the quickplay model could do in a game. Added `gameplay_ml/demo.py`, `demo.html` and `tests/test_demo.py`. It loads our own E08 selected XGBoost model from the manual results folder. It checks the saved metadata and settings and uses the same five pre-attempt inputs. No training or test CSVs are read and no new models are fitted for the demo.
- The game uses an 8x8 board and five colors. Standard gives 12 moves, Practice gives 18. We show the loss score and the five counts used at the time of prediction. If the score is at least 0.5, suggest Practice, but let the player choose. This is an illustrative rule, not an optimized difficulty policy. No ads or monetization.
- Counts update only when starting/completing/resetting/retrying an attempt; resets don't count as losses. The move limit stays fixed during an attempt. The server is local only, with session history in memory and no logging or data upload.
- Four demo tests passed, including synthetic saved-model inference, a win on the final move, loss/retry/reset bookkeeping, choice override and loopback HTTP. JavaScript syntax checked. Tried the headless browser smoke test, but the Chromium executable is missing in this environment. Actual browser testing with my Windows E08 model is still pending. No extra library or dependency changes.
- Next: run the demo on my laptop and verify playing a board, resetting/retrying and the prediction dashboard. Then finish reproducibility and the five-page report. See `docs/demo.md`.

## 2026-11-28 - E08 final quickplay evaluation and plots completed (T11a.5b.3b)

- I ran both final evaluation commands locally on Windows/Python 3.11.9. Manual took 93.8 seconds and AutoGluon took 14.1 seconds. Both trained frozen settings and evaluated the same 44,109 later matched attempts. No HPC needed.
- Verified both ZIPs, the exact protocol hash (Windows CRLF), source/split hashes, dependency versions, frozen model settings, group sizes, AutoML refit counts and all 24 model/group rows. Verified confusion totals, accuracy, balanced accuracy, precision, recall and F1 against counts; Brier scores agree with the group-weighted aggregate. Ranking metrics are recorded from the submitted aggregate exports, not independently recomputed from player-level predictions.
- Saved under `docs/experiments/E08/`. Manual ZIP SHA-256: `845f5592830d0d32cd17359f3e4aa72060b4c1887021cd25dc78cba08607c8cb`; AutoML ZIP SHA-256: `59f89ca921745cd3dc02a9b80e8c91e9ddcbb251e47f2d6a7fb62df118bbee59`.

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

| Tuned XGBoost group | Attempts | Loss rate | AP | ROC-AUC | Accuracy | Recall | Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All | 44,109 | 39.1% | 0.7012 | 0.7968 | 72.44% | 60.09% | 0.1780 |
| Seen in training | 36,079 | 37.4% | 0.6963 | 0.8049 | 73.75% | 57.28% | 0.1729 |
| Absent from training | 8,030 | 46.4% | 0.7074 | 0.7452 | 66.55% | 70.28% | 0.2013 |

The absent-player group had higher loss prevalence and higher AP but lower ROC-AUC, accuracy and worse Brier score than the seen-player group. AP depends on class prevalence, so the higher raw AP does not mean the model generalizes better to absent players. At threshold 0.5, it identifies a higher proportion of losses in that group but also incorrectly predicts losses for 36.7% of wins versus 16.4% for seen players. The groups are defined by the presence of player IDs in training, not by game-install status. Repeated attempts mean metrics are attempt-weighted, not independent-player evidence.

- Added `plot_quickplay.py` and a plot test. Generated and visually reviewed three PNG figures, archived the SVGs and captions under `docs/figures/`. All figures use E05–E08 aggregates only; no new training or holdout tuning. The test passed.
- Both retention and quickplay modeling are finished. Next: a small local gameplay demo using the frozen XGBoost loss model, reproducibility/container check and the five-page research report. The demo can show a voluntary difficulty suggestion, not a proven increase in retention, ad acceptance or money earned.

## 2026-11-28 - E07 AutoGluon and final model setup (T11a.5b)

- E07 used the same outer folds and the earlier inner split with a one-hour purge. All five folds finished in 13.3 seconds on Windows. LightGBM was skipped each time, so only LR and XGBoost actually trained; the aggregate export does not establish the cause of the skip. The inner weighted ensemble selected just LR for the first three refits and both families for the last two. We verified the inner/refit counts, exact fold scores, package versions, hashes and summary arithmetic. The effective two-family AutoGluon method had mean AP 0.7364 (SD 0.0577), slightly behind tuned XGBoost (0.7454). We will not call this a full three-family experiment or try to fix it by changing selection after seeing test outcomes.
- Archived the aggregate ZIP results under `docs/experiments/E07/`. ZIP SHA-256: `bf07beb2bb25897928b5caa7d609aa9e4ad35bc9c55e83940c5813eb19ec1c6f`. The test was not used.

| Model (validation) | Mean AP ± SD | ROC-AUC | Accuracy | Recall | F1 | Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| XGBoost (tuned) | 0.7454 ± 0.0518 | 0.8184 | 0.7392 | 0.6492 | 0.6588 | 0.1688 |
| AutoGluon (two families) | 0.7364 ± 0.0577 | 0.8115 | 0.7333 | 0.5653 | 0.6116 | 0.1805 |
| Random Forest (tuned) | 0.7252 ± 0.0573 | 0.8079 | 0.7272 | 0.6606 | 0.6548 | 0.1748 |
| Logistic Regression (tuned) | 0.7059 ± 0.0408 | 0.7813 | 0.7248 | 0.5405 | 0.5972 | 0.1948 |

- E08: choose tuned XGBoost based on validation AP before opening the final test. Freeze the dummy, untuned and tuned LR/RF/XGBoost and the effective two-family AutoGluon settings. Refit the manual models on all 176,375 earlier attempts. AutoGluon uses 141,048 inner fit rows, 35,275 inner tuning rows and excludes 52 gap rows; its selected component refits use 176,323 rows. Test prediction once for each model, threshold 0.5, with overall and subgroup metrics (36,079 attempts from players seen in training and 8,030 from players absent in training), plus confusion matrix counts. Both groups include wins and losses. Do not use any test result to change the selected model or threshold.
- Added `evaluate_quickplay.py` and synthetic tests for group counts, confusion matrices, and the reduced AutoGluon portfolio. Both tests passed in the AutoML environment; the manual environment passed the metrics test and skipped the AutoML-specific test as expected. Saved E08 protocol before final evaluation and checked the original ZIP/split hashes and subgroup counts without fitting or scoring anything. No new test metrics yet.
- Next: run the two final evaluation commands on my laptop and upload only the result ZIPs. No HPC.

## 2026-11-28 - E06 finished on my laptop (T11a.5a.2)

- Ran all 185 fits on my Windows laptop (Python 3.11.9). The original configurations reproduced E05 AP to four decimal places. All dependencies were already installed.
- Checked the uploaded result ZIP against the frozen protocol. The source and training CSV hashes, folds, grids, settings, versions and seed all matched. Recalculated every mean/SD and best candidate from the 185 unique fold rows. All 37 candidates and comparison rows checked out. Saved aggregate metrics under `docs/experiments/E06/`. ZIP SHA-256: `b0db1f5577d55bd16eccefafe6e9ff752a3bc25c42400824d687073807d691ce`.
- Total wall time: 559.6 seconds (9.3 min). Searches: LR 43.1 s, RF 453.6 s, XGBoost 54.0 s. No blocker or HPC needed.

| Model | Original AP | Tuned AP ± SD | AP change | ROC-AUC | Accuracy | Precision | Recall | F1 | Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| XGBoost | 0.6977 | 0.7454 ± 0.0518 | +0.0477 | 0.8184 | 0.7392 | 0.6799 | 0.6492 | 0.6588 | 0.1688 |
| Random Forest | 0.6214 | 0.7252 ± 0.0573 | +0.1037 | 0.8079 | 0.7272 | 0.6576 | 0.6606 | 0.6548 | 0.1748 |
| Logistic Regression | 0.7059 | 0.7059 ± 0.0408 | +0.000003 | 0.7813 | 0.7248 | 0.6990 | 0.5405 | 0.5972 | 0.1948 |

XGBoost moved into first place on mean validation AP, and Random Forest had the largest gain. Logistic Regression barely changed. XGBoost with just depth 2, 100 trees, learning rate 0.1 and min child weight 1 was the best setting. Random Forest used 100 trees with depth 10 and minimum leaf size 15. Logistic Regression used C=100, without class weighting; the gain was negligible. Limiting tree depth/leaf complexity appears useful on these folds. We cannot conclude that the differences generalize until final testing. Tuned XGBoost has lower recall at the fixed 0.5 threshold than its untuned version, even though AP and Brier improved. No final test results yet.

- Next: a smaller three-model AutoGluon comparison (E07). We already ran AutoGluon on retention, but it needs a separate environment and my laptop had low-memory warnings there. Limit this quickplay portfolio to LR, LightGBM and XGBoost, keep memory guards on, and use the same outer folds with a purged inner holdout. Added the script and two synthetic tests; both passed in the pinned Linux AutoML environment, including the selected-model refit. Saved the E07 protocol before any real E07 fits. We'll run it on my laptop; if models skip, log that and decide whether the portfolio is viable. No test-set predictions.

## 2026-11-28 - E06 tuning setup for my laptop (T11a.5a)

- Decided to keep training on my laptop for now instead of using the HPC. Made `gameplay_ml/tune_quickplay.py` with a smaller grid than the retention search. Random Forest took most of the E05 runtime, so we are limiting its search to six shallower settings plus the original one.
- 12 Logistic Regression, 7 Random Forest and 18 XGBoost configurations = 37 candidates and 185 fits across the same five folds. One CPU thread, seed 42 and the same package versions as E05. The original settings are included in each grid, so we compare against the baseline reproduced on the same computer, and also keep the archived Linux E05 AP.
- The script checks the exact training hash, folds, source, features and model settings. It does not read test.csv. Saved the E06 protocol before starting the actual search. All three new synthetic tests passed and the previously prepared real E05 split passed the verification check without fitting a model.
- Next: run E06 in my existing Windows virtual environment and share the aggregate result ZIP. No actual E06 scores or laptop runtimes yet. See README for the commands.

## 2026-11-28 - E05 quickplay baselines finished (T11a.4)

- We added `prepare_quickplay.py`, `train_quickplay.py`, the pinned quickplay requirements and four tests. The split was reproduced from the exact uploaded ZIP. It matches our archived counts and fold boundaries, with 176,375 training attempts, 61 in the gap and 44,109 test attempts.
- We kept the five earlier event counts as features and made loss the positive class. The 44,109 test attempts were set aside; the training script reads only train.csv and the split summary. Saved the protocol and model settings in GitHub before fitting the real models.
- Ran the same four untuned baseline settings as E01 on five expanding chronological folds. Used one CPU thread and seed 42 in the existing Linux Python environment. All 20 fits finished. Verified the 20 distinct fold records, summary means and SDs, hashes, class prevalence and time boundaries. Four new tests passed; 16 tests passed overall, with two AutoGluon-specific tests skipped in this environment.

| Model | Mean AP ± SD | ROC-AUC | Accuracy | Precision | Recall | F1 | Brier | Mean fit (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.7059 ± 0.0408 | 0.7813 | 0.7248 | 0.6990 | 0.5404 | 0.5972 | 0.1948 | 0.075 |
| XGBoost | 0.6977 ± 0.0399 | 0.7938 | 0.7200 | 0.6388 | 0.6854 | 0.6589 | 0.1833 | 0.454 |
| Random Forest | 0.6214 ± 0.0741 | 0.7322 | 0.6708 | 0.5707 | 0.6542 | 0.6056 | 0.2062 | 12.517 |
| Dummy | 0.4008 ± 0.0470 | 0.5000 | 0.5911 | 0.0960 | 0.2000 | 0.1297 | 0.2437 | 0.003 |

- Logistic Regression is in front on our main metric, AP for recorded losses. XGBoost is close (0.0082 behind), and catches a higher share of losses (68.5% vs 54.0%) at threshold 0.5, with lower Brier error. Random Forest was more variable. These are fold means, not final test results. Dummy's recall is not always zero: its training prior was above 0.5 in fold 1.
- Total runtime was 69.6 s, including loading and verification. RF took 62.6 s in model fitting across five folds compared to 2.27 s for XGBoost and 0.375 s for LR. No blocker or HPC was needed for this run. A 24-config search at the untuned RF speed would take roughly 25 minutes serially, although shallower trees may be much faster; measure before making a larger allocation.
- Next: T11a.5a, set our tuning grid and compare the tuned models on these same folds. Keep the test set untouched until the settings are frozen. The unmatched attempts are still excluded and our loss model only applies to matched outcomes; no causal or revenue claim.

## 2026-11-28 - Extended export finished and audited (T11a.2)

- I was signed into the wrong Google account in Colab, which caused the 403 error. Signed in with the correct account and got `flood_it_extended.zip`. No permission, billing or SQL changes were needed.
- Checked the ZIP, manifest row counts, label windows and feature counts. Both SQL statements match the repo, and BigQuery reports 1.286 GiB billed, below our 25 GiB scan cap. No player-level data went into GitHub. Saved the export hash and aggregate results in `docs/experiments/extended_data_audit.json`.
- Ad rewards: 3,947 eligible players, but only 50 earned a reward in the next seven days (44 in training, six in test). We have 182 future reward events; predicting ad acceptance or revenue still isn't possible from these labels. We'll leave this target for later rather than train a model with too few test positives.
- Quickplay: 523,430 starts from 10,166 players. We matched 220,545 (42.13%) to wins/losses from 7,581 players: 129,293 wins and 91,252 losses. Most missing outcomes were interrupted or restarted. Do not treat unmatched attempts as losses.
- The proposed chronological quickplay split gives 176,375 training attempts, 61 excluded near the boundary and 44,109 test attempts. Five time-ordered validation folds each have 29,396 attempts and both classes. 1,599 players appear in both train and test; we'll report seen and unseen-player test results separately.
- Next: build the quickplay training pipeline using the five earlier event counts and loss as the positive label. The evaluation plan is in `docs/extended_data.md`. No quickplay models trained yet. We'll time the baseline before deciding if we need the HPC. E01-E04 are unchanged.

## 2026-11-28 - BigQuery access issue (T11a.2)

- I tried running the extended export in Colab. The first dry run returned a 403 Forbidden error because the signed-in account does not have `bigquery.jobs.create` on the selected Google Cloud project. Neither query ran, and we have no new data from this attempt.
- Checked Google's BigQuery documentation. We need to confirm we are using the same Google account and sandbox project that worked for the first export. If the account is correct, the project administrator needs to grant the BigQuery Job User role. No changes to the SQL, billing or permissions were made.
- Next: fix the account/project access, rerun the dry-run cell and only continue with the export if the scan is within the cap. Keep the completed retention experiments unchanged.

## 2026-11-28 - Getting more gameplay data (T11a)

### What we did

- We went back through the event inventory and checked what information we have for quickplay and ad rewards. There are 523,430 recorded quickplay starts and 1,912 recorded ad rewards from 354 players. We still need the player-level labels before we know if we have enough data for either model.
- Made two SQL files and a new Colab notebook. The first table uses the first 24 hours to predict whether a player earns an ad reward in the next seven days. The second tries to match each quickplay start with a win or loss on the same board within one hour. We leave unclear matches blank instead of assuming they lost.
- Added an audit script that checks the labels, counts and time windows and tells us how many positive and negative examples we would have after a chronological split. It also checks how many players appear in both parts of the quickplay split.
- Both SQL files passed a BigQuery-dialect syntax check. The notebook code compiled and contained the same two queries as the SQL files. All three new synthetic audit tests passed. These checks are not a live BigQuery run, so we still have to check the dry run and actual export.

### What got in the way

- The data we already exported doesn't have the detailed events we need for these two models. The new notebook is ready, but we still need to run it through our existing BigQuery project. No billing or new project needed.
- We can predict whether someone earns a recorded reward, not whether they accept an ad or how much money they generate. We also can't assume a missing outcome means a loss.

### Next up

Run `notebooks/flood_it_extended_export.ipynb` in Colab, check the scan estimate and download `flood_it_extended.zip`. Once we have it, we'll run the audit and decide which model has enough data to train. Keep the retention results as they are.

## 2026-11-28 - T11 paper figures completed

- Added `gameplay_ml/plot_results.py`, `requirements-plots.txt` and a figure-generation test.
- Used only archived aggregate E01–E04 metrics. Validated E01/E02 baseline AP consistency and the 790-player confusion-matrix totals. No new model fits or test-driven changes.
- Generated three SVG and 300 DPI PNG figures: before/after tuning (mean AP and sample SD), validation versus held-out AP (including the different dummy prevalences), and four final confusion matrices at threshold 0.5. Reviewed each PNG visually; archived SVGs and proposed captions in `docs/figures/`. The plotting test passed.
- What we learned: tuning helped Random Forest the most. The models ranked differently on the test set, and the confusion matrices show how many players who actually returned were missed. The validation-selected Logistic Regression correctly identified 54 of 177 returners; tuned XGBoost identified 71. Accuracy alone overstates usefulness because 613 of 790 test players did not return. Error bars represent descriptive fold SD, not confidence intervals.
- No blocker or HPC required. T11 complete; next is the enriched gameplay/reward-data feasibility check (T11a). It must be a separate exploratory analysis with a prespecified evaluation protocol; do not use the E04 test results to choose configurations.

## 2026-11-28 - Windows AutoML replication and E04 final test evaluation

- I ran AutoGluon again on my Windows laptop after we fixed the typing_extensions issue. All five outer folds finished. Console AP values: 0.4869, 0.6358, 0.5423, 0.5812, 0.5008; mean 0.5494. Low available memory (184–455 MB reported) caused LightGBM to skip in all five folds via its memory-early-stop callback ('NoneType' object is not iterable); XGBoost emitted memory warnings. Do not count this as an exact six-model replication. Use the verified Linux E03 result for the formal comparison. No need to disable memory guards or install PyTorch.
- Before we looked at the test results, we saved the E04 protocol in GitHub. It includes the tuned Logistic Regression we chose during validation, the other baseline/tuned models, the 0.5 threshold, the AutoGluon models and the package versions. Added evaluate_retention.py. Verified original export hash, train hash, chronological split contents and disjoint time windows. Both environments evaluated the same 790 players (177 positive, 613 negative).
- Manual environment initially lacked XGBoost after environment restart; installed the exact 3.0.5 dependency in that environment before manual training. AutoGluon successfully trained all six model families in clean Linux; refitted component models used 2,529 rows (1,970 inner fit + 559 tuning; 266 inner-gap rows excluded). Manual models used all 2,795 training rows.
- Saved both sets of results and the protocol under docs/experiments/E04/. We checked the file hashes and used the confusion matrices to verify accuracy, precision and recall. Individual predictions and player IDs were left out of GitHub.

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

- AutoGluon had highest observed test AP, while tuned XGBoost led ROC-AUC and F1 and tuned Logistic Regression led accuracy. The validation-selected model remains tuned Logistic Regression; we do not choose a new winner or tune settings using test data. Differences between models are small on this single later cohort. Test AP was lower than validation AP; lower test return prevalence (22.4% vs 28.8% mean validation) and temporal differences are plausible factors, not proven explanations.
- All tuned classifiers improved test AP compared with their untuned versions. No HPC needed for these CPU experiments. Next: T11 plot results and explain the model comparison, then reproducibility/containerization and report; optional new targets must use a new prespecified evaluation rather than tuning this test set.

## 2026-11-28 - Fix AutoGluon clean-install error on Windows

- The AutoML packages installed on my laptop, but trying to import AutoGluon gave us ModuleNotFoundError: No module named 'typing_extensions'. The earlier Linux environment inherited typing_extensions from the system Python, masking the missing dependency. The error occurred before model training; it does not change E03 results.
- Added typing_extensions==4.16.0 to requirements-automl.txt. Tested a fresh Linux virtual environment without system site packages, installed the corrected requirements, ran pip check (no broken requirements), and reran all five real validation folds. Every AP score matched the archived E03 results exactly; mean AP remained 0.5524.
- Ryan can repair the existing Windows virtual environment with the updated requirements (no need to recreate it) and rerun train_automl. Windows-specific verification is pending. Do not install PyTorch just to suppress optional GPU detection warnings; this experiment is CPU-only.

## 2026-11-28 - E02 Windows replication and E03 AutoGluon comparison

- I ran E02 on my laptop. All 360 fits finished, and the baseline and tuned mean AP scores matched our Linux run to four decimals. Reported Windows search times: Logistic Regression 2.5 s, RF 46.4 s, XGBoost 15.8 s (64.7 s combined). These are console-reported rounded times, not a verified full duplicate result archive.
- Installed AutoGluon Tabular 1.5.0 in a separate environment because its SciPy constraint conflicts with E01/E02. Added reproducible requirements, training code and tests. Six CPU model families (LR, RF, XT, LightGBM, CatBoost, XGBoost) compete and ensemble on an inner time-ordered holdout with a seven-day purge; no outer validation or test data is used in selection.
- Issue: refit_full(train_data_extra=...) wasn't using the extra gap rows like we expected. We removed that argument, checked the number of rows each model actually trained on and ran it again. AutoGluon used fewer training rows as a result. All five outer AP scores reproduced exactly.
- AutoGluon mean validation AP 0.5524 (SD 0.0567), ROC-AUC 0.7395, accuracy 0.7494, F1 0.3914. It selected a weighted ensemble on each fold. Total fit/refit time 12.68 seconds; no HPC required. Optional PyTorch/CUDA warnings and small-sample quantile warnings were nonfatal.
- Ten tests passed, and all aggregate metrics match the fold records. Archived E03 only as aggregate data. T10 validation finished; final test evaluation still pending. See experiment_notes.md for the full method and comparisons.

## 2026-11-28 - E02 hyperparameter tuning completed (T09)

### What we did

- Added `gameplay_ml/tune_retention.py` with GridSearchCV and two synthetic tests. Used the exact E01 data and five purged folds; 72 configurations and 360 total fits. No final test rows accessed.
- The local execution environment became available. Installed XGBoost and created an isolated Python environment with the same E01 library versions. E02 ran on Linux/Python 3.12.14 rather than Ryan's Windows/Python 3.11.9; all three original configurations reproduced E01 mean AP exactly.
- Archived aggregate metrics and settings in `docs/experiments/E02/`, and documented the search grids, best parameter settings and interpretation in the experiment notes.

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

- The tree models got a lot better, especially Random Forest. Logistic Regression was still slightly ahead in AP, but the scores were too close to call a clear winner before testing.
- Eight unit tests passed. Verified 360 unique fold rows and all candidate summaries/best choices against the recorded scores. Total search wall time: 37.614 seconds. The earlier environment blocker is resolved. No HPC was required for this experiment.

### Next up

T10: AutoGluon comparison on the same features, training rows, chronological validation folds and AP metric. Check compatibility in a separate environment; run the same CPU experiment locally or use the HPC if dependency support or runtime warrants it. Freeze the final comparison settings before opening the held-out test set.

## 2026-11-28 - E01 baseline results from Ryan's laptop (T08)

### What we did

- I ran the baseline experiment on my Windows laptop using Python 3.11.9, NumPy 2.2.6, SciPy 1.17.1, scikit-learn 1.7.2, XGBoost 3.0.5, threadpoolctl 3.8.0 and one CPU thread. All 20 model/fold fits returned results. This resolved the previous execution environment blocker.
- Checked the uploaded experiment metadata against our original export hash, verified the training CSV hash against the locally reproduced split, confirmed all five fold sizes and class prevalence, and independently recalculated every mean and sample standard deviation from the 20 fold rows. All matched. The run metadata reports test_used=false.
- Saved the aggregate output files in `docs/experiments/E01/`. We did not put player-level data or credentials on GitHub.

| Model | Mean AP ± SD | ROC-AUC | Accuracy | Precision | Recall | F1 | Brier | Mean fit (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.5793 ± 0.0514 | 0.7407 | 0.7579 | 0.6902 | 0.2866 | 0.4044 | 0.1720 | 0.0038 |
| XGBoost | 0.4921 ± 0.0433 | 0.6823 | 0.7219 | 0.5210 | 0.4082 | 0.4568 | 0.2057 | 0.0665 |
| Random Forest | 0.4664 ± 0.0394 | 0.6861 | 0.7082 | 0.4898 | 0.4299 | 0.4565 | 0.2017 | 0.1614 |
| Dummy | 0.2884 ± 0.0413 | 0.5000 | 0.7116 | 0.0000 | 0.0000 | 0.0000 | 0.2058 | 0.0003 |

### What we learned

- Logistic Regression ranked first by the prespecified primary metric, average precision, in all five validation folds. It improved AP by 0.2909 absolute over the dummy model (about twice the baseline AP) and by 0.0872 over untuned XGBoost. It also had highest mean ROC-AUC and lowest Brier score.
- At threshold 0.5, Logistic Regression has high precision but low recall. It misses about 71% of recorded returners in the validation folds. XGBoost and Random Forest achieved higher F1 and recall at the same threshold, despite worse ranking performance. A threshold can be selected using training validation predictions later if justified by the use case; do not tune it on the held-out test set.
- The scores vary from fold to fold. These were only our validation results, and we had not used the 790 test players yet.
- The 20 model fits took 1.160 seconds combined (not counting the entire program). For this small dataset we don't need the HPC yet. We'll time the tuning and AutoGluon experiments before deciding if we should run them there.

### Next up

T09: run hyperparameter search with the same folds, primary AP metric and fixed seed. Compare untuned and tuned configurations; retain the final test set for the end of model selection.

## 2026-11-27 - Baseline experiment code and paper notes (T08)

### What we did

- Added `gameplay_ml/train_baselines.py` and fixed starting configurations for DummyClassifier, Logistic Regression, Random Forest and XGBoost. Logistic Regression scales features inside each fold. The two tree models do not require scaling.
- Reuse all five chronological validation folds and the exact five initial gameplay features. The script never opens the final test CSV.
- Select using mean average precision (AP); record mean and standard deviation for AP, ROC-AUC, accuracy, balanced accuracy, precision, recall, F1, Brier score and fit time. Use probability threshold 0.5 and seed 42. Record package versions, platform, hashes, configuration and fold indices in experiment.json.
- Added two synthetic experiment tests and requirements-baselines.txt. Added a standalone Colab notebook to reproduce the split, run all tests, train the four baselines and download only aggregate results.
- Created `docs/experiment_notes.md` for the paper: research question, verified dataset counts, feature and label definitions, split protocol, experiment settings, evaluation metrics, hypotheses, limitations and future tuning/AutoGluon/HPC comparisons.

### Blocker and workaround

- The current Python execution environment is unavailable, so we could not run the new tests or execute E01 on real data. No training metrics or runtime have been measured. Do not record estimated or synthetic scores as real results.
- Run the self-contained `notebooks/retention_baselines.ipynb` in Colab with the existing Flood-It ZIP. No BigQuery calls or Google Cloud credentials are needed. Alternatively run the Python scripts on a local CPU. We did not create new cloud resources or start any HPC jobs.

### Next up

Run E01, verify the result ZIP and add the actual fold-level and mean validation results to the experiment notes. Compare the models before beginning T09 hyperparameter selection.

## 2026-11-27 - Prepare the retention training and testing sets (T07)

### What we did

- Added `gameplay_ml/prepare_retention.py` to load the Colab ZIP, check required fields and split players chronologically. It writes ignored local train/test CSVs and a summary with the five validation folds.
- Features: first 24 hours of total events, sessions, level starts, level ends and scores posted. The target is whether a session starts in the next seven days. IDs and timestamps are only for checking and splitting, not model inputs.
- The last approximately 20% of players are the final test set. Players with a common prediction timestamp stay together. Remove training rows whose seven-day label windows extend past the earliest test prediction.

| Split | Players | Returned | Did not return |
| --- | ---: | ---: | ---: |
| Training | 2,795 | 818 | 1,977 |
| Gap (excluded) | 362 | 81 | 281 |
| Test | 790 | 177 | 613 |

- First test prediction: September 9, 2018, at 01:44:20.385 UTC. All training labels end by that time.
- Five expanding-window validation folds on training data only, using the same seven-day gap before each validation block. Each validation fold contains 466 players; training sizes are 357, 663, 1,146, 1,448 and 2,073. Both classes appear in all training and validation folds.
- The 72.7% overall non-return rate is why accuracy alone is not enough. Compare PR-AUC, recall, precision and F1 with a dummy baseline; reserve held-out testing until model selection and tuning are done.

### Verification

- Four unit tests passed for timestamp ties, time gaps, five folds, sorting/label conversion, duplicate IDs and invalid feature windows.
- Verified all 3,947 player IDs accounted for without overlap, all split/fold training label windows end before or at the next evaluation prediction, and identical outputs on rerun.
- No new packages, HPC jobs or database queries required. No model trained yet. Raw player rows and generated split files are not committed.

### Next up

T08: train and compare baseline models using the validation folds. Run `python -m gameplay_ml.prepare_retention path/to/flood_it_audit.zip` from the repository root to reproduce these splits.

## 2026-11-27 - Flood-It! data obtained and audited

### What we did

- I ran the notebook and uploaded `flood_it_audit.zip`. This resolves the Google authorization blocker for the initial export.
- Checked ZIP integrity, all four CSV row counts against the manifest, and the event inventory total against the dataset summary. All checks passed. The manifest records 1.823 GiB estimated and 1.825 GiB billed, below the 25 GiB cap. Billed bytes are usage, not a statement of dollars charged.
- Source: 5,700,000 events, 15,175 unique players, 114 days from June 12 through October 3, 2018. There are 37 event types and 205 event/parameter pairs. No missing player IDs, timestamps or event names in the summary.
- Candidate training table: 3,947 unique players (91.4% of the 4,319 players with a recorded first_open), 1,076 returned in the next seven days (27.26%) and 2,871 did not (72.74%). All required fields are present, no duplicate players, all feature windows are 24 hours, all feature counts are nonnegative and event-specific counts do not exceed total early events. The earliest and latest first-open timestamps are June 12 and September 26, 2018 UTC.
- The export contains 1,912 ad_reward events across 354 players. It has ad unit, type, reward value and some ad event IDs, but the inventory does not show ad offers, declines or ad revenue. We can investigate prediction of future recorded rewards, not acceptance probability or cash revenue.
- Quickplay has 523,430 starts, 191,088 completions, 137,035 failures and 122,278 resets. The board parameter is present on starts, completions and failures. These support exploring a level-success model, but we need to establish reliable attempt/outcome matching first. Only 27 in-app purchase events from 27 players were recorded, so we will not prioritize a purchase model.
- Selected seven-day return as the first model target. The first five features use the first 24 hours, and the label uses only subsequent activity. A majority-class baseline is necessary because about 73% of this cohort did not return.

### Next up

- Finalize chronological splitting and use time-aware validation. A candidate 80/20 chronological split gives 790 test players; requiring training label windows to end by the first test prediction retains 2,795 training players and excludes 362 near the boundary. Confirm tie handling and split implementation before training.
- Compare the dummy baseline, Logistic Regression, Random Forest and XGBoost. After establishing baseline performance, consider adding quickplay and reward features and a separate future ad-reward target. Keep raw IDs and player-level CSVs out of Git.
- No models have been trained yet. No HPC is needed for the initial table of 3,947 rows.

Export SHA-256: `474e7ed636a5891ace36645fe5d5bc6b593be47b8f3abaef26ef9eee7ed67c79`.

## 2026-11-26 - Colab account access and runtime authorization

- Successfully signed in to Colab and opened the export notebook. Started a Python runtime.
- Reviewed the code and Google's documentation before authorizing the notebook. It queries only the public Flood-It dataset, uses dry runs and a 25 GiB scan cap, and does not read private Drive files or change cloud settings.
- The additional Google credential authorization failed at the account verification step with a sign-in error. No live BigQuery query results were obtained.
- Next: complete notebook authorization through a trusted browser or run the same notebook locally in the user's signed-in Colab session, then provide the exported ZIP for the dataset audit.

## 2026-11-26 - Colab sign-in follow-up

- Tried opening BigQuery again. The console returned Site Unavailable. Colab opens, but the shared browser is still signed out after the sign-in attempt expired.
- Uploaded the verified export notebook to Google Drive so it is ready to open from an authenticated Colab session. The notebook contains the four SQL queries and the same 25 GiB cap.
- Still blocked on live BigQuery access and getting the ZIP with real data. No actual queries ran and no model training started.

## 2026-11-26 - Getting access to the data

### What we did

- Confirmed that Google offers free BigQuery sandbox projects without a credit card or paid billing. Google documents a free allowance of 1 TiB of query processing each month.
- Made `notebooks/flood_it_export.ipynb` so we can get the data in Colab with a Google sign-in and project ID. The notebook estimates query sizes first, applies a 25 GiB per-run cap and exports the initial results into one ZIP. It uses the same four SQL queries we already wrote.
- Updated the README, task list and data audit instructions with the steps to get the data.

### Blockers and how we handled them

- We still need an authenticated BigQuery-enabled project to run the actual queries. The Colab workflow allows Ryan to authenticate on his own account and send us the exported data. We do not need to exchange credentials or set up paid services.

### Verification

- All notebook code cells compiled and the four embedded queries matched the SQL files in the repo.
- Tested the notebook export with mock query results. It wrote four CSVs and a manifest into a ZIP successfully. Live BigQuery authentication and query execution are still unverified.

### Next up

Run the notebook with a sandbox project. Get `flood_it_audit.zip`, review the actual events and candidate retention rows, and decide which model we should start with.

## 2026-11-23 - Project setup and data audit

### What we did

- Created the private GitHub repository with the proposal plan, basic Python audit script, Dockerfile and folders for the data and results.
- Reviewed the project instructions and kept the main goal focused on adaptive gameplay, retention and rewarded ads. Purchase prediction is something we can add if we have time.
- Checked Google's Flood-It! dataset documentation and confirmed it is an obfuscated sample covering 114 days. The actual table still needs to be queried.
- Added a prioritized task list, this log, more detailed dataset inventory queries and instructions for exporting the first candidate retention table.
- Decided to use the first 24 hours of observed new-player activity as a possible feature window and the following seven days as a possible label window. We will review the real sample counts before choosing the final target.

### Blockers and how we handled them

- BigQuery requires a Google Cloud project with the BigQuery API enabled. The current coding environment has no `bq` or `gcloud` CLI. We also tried opening the BigQuery console, but it showed "Site Unavailable" on both attempts. We prepared the queries and documented how to run them. We still need access to a project (the free sandbox is an option) and actual query results. No paid resources were created.
- The public sample is obfuscated. We need to check event names, parameters and the dates before assuming it has ad offers, level outcomes or revenue amounts. We added SQL to check the available parameters and count candidate retention rows.
- The Docker runtime is not installed in the current coding environment. We can test the Python audit directly for now, and verify the container later on a machine with Docker or a compatible HPC container runtime.

### Verification

- The starter CSV audit ran on a small synthetic example. It counted three events from two players and caught a missing timestamp. It also correctly rejected a CSV missing a required column. These are test results, not gameplay findings.
- The retention table audit accepted a two-player synthetic CSV with one returning player and one who did not return. It rejected a second example with a duplicate player, an invalid time window and a negative count.
- Tested the retention query logic with synthetic events in SQLite, using a stand-in for BigQuery's `COUNTIF`. It correctly excluded incomplete follow-up, kept future events out of the input features and handled both time-window boundaries. The actual SQL queries still need a live BigQuery run for verification.
- Python compilation and `git diff --check` passed.

### Next up

T03: access BigQuery. T04: collect the inventory results. Then check the candidate retention cohort, and decide whether retention or another target has enough usable data for our first model.
