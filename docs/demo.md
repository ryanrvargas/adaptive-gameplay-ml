# Color Shift - gameplay demo

I wanted to make the game more than a loss prediction. Color Shift now uses both models and gives the player a choice to watch a simulated ad in exchange for moves or points. It is an original Flood-It-style puzzle, not the original app. The game is a demonstration of the research, not a new test dataset.

## Run on my laptop

Stop the old server with Ctrl+C. From the repo root with the same manual ML environment used for E08:

```powershell
git pull --ff-only
python -m pip install -r requirements-quickplay.txt
if (!(Test-Path results/retention_demo_model/experiment.json)) {
    python -m gameplay_ml.demo_retention
}
python -m gameplay_ml.demo
```

The browser opens at http://127.0.0.1:8765. If it doesn't, enter the URL manually. Press Ctrl+C to stop. Use `--port 8766` if the default port is busy, or `--seed 42` for a reproducible starting board.

The retention build uses only the original 2,795 E04 training players and frozen Logistic Regression settings. If the split is missing, run `python -m gameplay_ml.prepare_retention data/raw/flood_it_audit.zip` first. Keep the original E08 `results/quickplay_final/manual/selected_model.joblib` and its `experiment.json`. If missing, run `python -m gameplay_ml.build_demo_model` with the prepared quickplay split and launch with `--model-dir results/demo_model`. Both rebuilds verify the archived protocol; neither reads the test CSV nor generates new holdout predictions. Only load our own trusted locally built model files. See [reproducibility](reproducibility.md).

## How to play

- Start from the top-left tile. Change the connected region's color to absorb adjacent tiles of that color. Fill all 64 tiles.
- Choose Standard (12 moves) or Practice (18 moves). The loss score is based on the five pre-attempt event counts. The game recommends Practice at a score of at least 0.5. The player always has both choices.
- If we run out of moves without winning, the game offers one optional simulated ad for three more moves. Declining ends the round; accepting starts a three-second simulation, after which we can claim the moves. No extra rescue is offered in that round.
- Win a round to earn 100 points. A separate optional simulated ad offers 50 bonus points. Declining does not remove the original 100 points.
- Accept, decline or cancel the simulation; the reward is credited only after the timer finishes and the player claims it. The same offer cannot be claimed twice.

## Scores and what they mean

The E08 XGBoost classifier uses prior starts, wins, failures, resets and retries. The score stays fixed for the attempt and updates on the next board or retry from pre-attempt history. It predicts the original recorded loss target. The difficulty suggestion is a fixed rule, not a separately trained model.

The E04 Logistic Regression classifier uses the first 24 hours of total events, sessions, level starts/ends and score submissions. Its target is a recorded session start in the following seven days. The local game maps its own events to analogous counts and displays a provisional score immediately, then freezes the counts after the first 24 hours. Starting the local server counts as a session. The anonymous local profile persists across server restarts and records whether a subsequent session started in that seven-day return window. This is one local profile, not a multi-player identity system. Loss history and points are session-only.

We cannot claim the models are calibrated on Color Shift, or that the recommendations improve retention or revenue. The first-day incomplete score is especially provisional. Ads are simulated and optional, with consistent offers based on the situation, not on the user's scores. Flood-It! does not give us explicit ad-offer and refusal labels, so we are not claiming a trained ad acceptance or revenue model.

## Local data collection

| File | What it records |
| --- | --- |
| `results/gameplay_log_v2.csv` | One row per ended round, pre-attempt loss score and features, recommended/selected mode, outcome, base and actual move limit, rescue moves and points earned before bonus |
| `results/reward_offer_log.csv` | One row per reward event, unique offer ID, pre-offer scores and features, round and mode, offered and granted moves/points, explicit choice or completion |
| `results/retention_profile.json` | Anonymous local player ID, first-open time, first-day event counts and observed return status |

The offer sequences distinguish offered, accepted, declined, completed, cancelled and abandoned. Unanswered offers are not declines. The optional ad is not real advertising. No payment, external analytics or data upload. We keep the original `results/gameplay_log.csv` from the logged pilot separate. All local results are ignored by Git. Use `--no-log` to disable all persistent records. Stop the server normally to log any active abandoned round or offer; a hard crash may leave an offer unfinished.

Check new logs:

```powershell
python -m gameplay_ml.audit_demo_log results/gameplay_log_v2.csv
python -m gameplay_ml.audit_reward_log results/reward_offer_log.csv
```

The reward audit reports explicit acceptance and completion counts by offer type, excluding unanswered offers from the acceptance-rate denominator. These are descriptive choices only, not validated predictions.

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


## Expanded demo verification

```powershell
python -m unittest discover -s tests -p "test_demo*.py" -v
```

Nine tests passed in the manual Linux environment, including the original six and three expanded tests for first-day profile persistence, the return window, simulated reward completion/choice logic and logs. JavaScript syntax passed. Both frozen models were rebuilt from training rows only (2,795 retention players and 176,375 quickplay attempts), and the local HTTP smoke test returned real predictions from both models. No new research metrics were computed. A visual browser check of this updated version on my Windows laptop is still needed.

For the Windows check: play until the extra-moves offer, accept and claim it, then on another offer decline; win at least one round and try the bonus points offer. Confirm the dashboard changes and inspect the two CSVs after stopping the server. We do not need screenshots after each round. The previous logged pilot was from the earlier game without these offers, so it remains separate.
