# Project tasks

We will keep this file up to date as we work through the project. Start with the highest priority task that is ready. Add new tasks here as we find more things to work on, and write down what happened in `LOG.md` when we finish a task or run into a problem.

## P0 - Get the data and choose a model target

- [x] T01 - Set up the repository, proposal, task list and work log.
- [x] T02 - Prepare the queries and a script to audit the data.
- [x] T02a - Make a Colab notebook to export the audit results using a Google Cloud sandbox project.
- [x] T03 - Get access to the Flood-It! dataset through BigQuery. Ryan successfully exported `flood_it_audit.zip`.
- [x] T04 - Run the event and parameter inventory queries. Record actual event counts, date range, missing values and available ad, level and purchase events.
- [x] T05 - Check the number of players with enough data to measure retention. Choose seven-day return as the first target (3,947 players, 1,076 returned). Ad rewards and level outcomes are follow-up targets.
- [x] T06 - Export the candidate training table and review the features, target distribution and remaining missing values.

## P1 - Train and evaluate the models

- [x] T07 - Finalize the feature set and use a chronological train/test split. Reserve about 20% for testing, with a seven-day gap so training labels are known before the earliest test prediction. Keep player IDs and timestamps out of model inputs.
- [x] T08 - Train a simple baseline, Logistic Regression, Random Forest and XGBoost. Compare with five-fold cross-validation on the training data. E01 verified: Logistic Regression leads with mean AP 0.5793.
- [x] T09 - Tune hyperparameters using grid or random search. E02 completed: 72 configurations, 360 fits, tuned mean AP Logistic Regression 0.5814, Random Forest 0.5769, XGBoost 0.5715.
- [x] T10a - Run AutoGluon on the same outer folds (inner chronological holdout plus purge); compare validation results. E03 mean AP 0.5524.
- [x] T10b - Freeze E02/E03 model settings and evaluate all final models on the 790 held-out players once.
- [x] T11 - Make the plots and save the evaluation metrics and best model configuration.
- [x] T11a.1 - Make the new SQL queries, Colab export notebook and audit script for quickplay and future ad rewards. Preliminary checks passed.
- [x] T11a.2 - Run the new Colab export and check the real class counts, matching coverage and chronological splits. Quickplay has 220,545 matched attempts; ad rewards have only 50 positive players.
- [x] T11a.3 - Choose the quickplay loss target, archive the aggregate audit and set up the evaluation plan before training. Keep the finished retention results unchanged.
- [x] T11a.4 - Prepare the quickplay split and train dummy, Logistic Regression, Random Forest and XGBoost baselines on five purged chronological validation folds. E05 complete: Logistic Regression leads with mean AP 0.7059.
- [x] T11a.5a.1 - Implement and freeze the laptop-friendly E06 tuning grid (37 candidates, 185 fits); verify the training split and tests.
- [x] T11a.5a.2 - Run E06 on Ryan's Windows laptop, verify the aggregate result ZIP, and compare against E05. Best tuned AP: XGBoost 0.7454, RF 0.7252, LR 0.7059.
- [x] T11a.5b.1 - Implement the bounded E07 AutoGluon portfolio and freeze inner splits; synthetic tests passed.
- [x] T11a.5b.2 - Run E07 locally and verify scores. All five folds completed; LightGBM skipped in every fold. Effective two-family AutoGluon AP 0.7364.
- [x] T11a.5b.3a - Freeze final E08 settings, select tuned XGBoost by validation AP, implement final overall and subgroup metrics, and verify synthetic tests and frozen split.
- [x] T11a.5b.3b - Run both E08 evaluations on Ryan's laptop and verify the result ZIPs. Tuned XGBoost leads with test AP 0.7012; settings remain frozen.
- [x] T11a.6 - Generate quickplay paper figures, subgroup confusion matrices and captions from E05–E08 aggregate results.

## P2 - Package the project

- [x] T12a - Verify the clean-source Python workflow, reproduce both exact splits and E01/E05 validation metrics, add the training-only demo rebuild and reproducibility guide.
- [x] T12b - Build and verify the manual Docker image on Ryan's Windows laptop. 28 applicable tests passed, seven optional skips; both split hashes and E01 validation reproduced. Optional AutoML/plot Docker targets untested.
- [ ] T13 - Write the final report (five pages or less) and make the submission ZIP.
- [x] T14 - Assess HPC need. All training and tuning fit within local CPU resources, so no HPC job was required.

## P3 - If we have time

- [ ] T15 - Try an ensemble and compare it with the best individual model.
- [x] T16a - Build Color Shift, a local playable puzzle with frozen XGBoost inference, optional difficulty suggestion and tests.
- [x] T16b - Initial gameplay smoke test on Ryan's laptop: Ryan reports about 15 rounds played; old version did not save per-round data.
- [x] T16c.1 - Add local persistent round CSV logging and test all outcome types, session appending and prediction snapshots.
- [x] T16c.2 - Verify the 14 logged rounds and independently reproduce the prediction scores. Archive aggregate pilot results only.
- [x] T16d - Expand the demo before the paper: frozen retention model, optional difficulty, simulated extra moves and bonus points, explicit offer-choice logs and tests. Both training-only rebuilds and the HTTP smoke test passed.
- [ ] T16e - Run the expanded game on Ryan's laptop. Verify both scores, accept/decline and claim rewards, audit the new log files, then proceed to T13.
- [ ] T17 - Predict whether a player will make a purchase and their future spending if we have usable purchase data.
- [ ] T18 - Estimate combined purchase and ad revenue if both monetary values are available.

## Next up

T16e first. Check the expanded gameplay demo on the laptop and verify the new logs. Then T13: finish the research report (five pages or less) and submission ZIP. The earlier Python and manual Docker reproducibility checks passed; rebuild the manual image if packaging the updated source.
