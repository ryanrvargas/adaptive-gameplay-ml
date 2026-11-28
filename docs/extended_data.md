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

The test boundary is September 11, 2018 at 18:48:58.384094 UTC. The five validation folds each have 29,396 attempts; the fitting sizes are 29,335, 58,679, 88,059, 117,493 and 146,901. Both classes are present in every fold. The archived audit records all exact validation boundaries and class counts. No quickplay model has been trained yet.

No existing experiment results are replaced by this export.
