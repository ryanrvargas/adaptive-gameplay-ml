# Color Shift - gameplay demo

The project started with the idea of using ML to adapt a game to how someone plays. Color Shift is a small original flood puzzle to demonstrate that idea. It uses the actual tuned XGBoost model we selected in E06 and saved during E08. It is not a copy of the original Flood-It app, and the demo does not create new research results.

## Run on my laptop

From the repo root, use the same manual ML environment used for E08:

```powershell
git pull --ff-only
.\.venv\Scripts\python.exe -m gameplay_ml.demo
```

The browser should open at http://127.0.0.1:8765. If it doesn't open, enter the URL manually. Press Ctrl+C in the terminal to stop. Use `--port 8766` if the default port is already in use, and `--seed 42` if we want the same starting board in a presentation.

Keep `results/quickplay_final/manual/selected_model.joblib` and its `experiment.json` from the verified E08 run. Only load our own trusted local model. The program checks the saved settings and input metadata against the E08 protocol; it does not open the training or test CSVs or retrain anything. If the saved file is missing, stop and let me know instead of rerunning final testing. No new dependencies, BigQuery, HPC or internet are required for play.

## How to play

- Start from the top-left tile. Choose a different color from the five options to change the connected region you own and absorb adjacent tiles of the same color. Numbers distinguish colors and outlined tiles show the owned region.
- Choose Standard (12 moves) or Practice (18 moves) before a round starts. Clear all 64 tiles to win; run out of moves to lose. You can reset the board without recording a loss, or retry the same board after a loss.
- At the start of a round the dashboard shows the model's recorded-loss score, the five previous-event counts and an optional suggestion. It suggests Practice if the score is at least 0.5, otherwise Standard. Both modes are always available; the player makes the final choice and the move limit does not change mid-game.
- On a new round or retry, the model receives the updated history. The current attempt's start and outcome are not added until after the prediction.

## How it connects to the research

The five inputs are the exact ordered E08 features: prior starts, wins, failures, resets and retries. The game gives a concrete example of converting the frozen classifier's output into a transparent choice to reduce difficulty. The rule and move limits are illustrative, not learned or optimized. A new player begins with zero counts. We do not have evidence that the original Flood-It model is calibrated for this custom game or that the suggestion improves retention, outcomes, ad watching or revenue. The model was trained on matched attempts only; resets are separate.

The server listens only on 127.0.0.1 and does not expose files or collect player data. Session history is in memory and clears when the server stops. No actual advertisements or monetization.

## Verification

Run the four demo unit tests:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_demo.py" -v
```

All four passed in the Linux baseline environment, including the synthetic saved-model fixture, loss/win/reset/retry logic and loopback HTTP checks. JavaScript syntax passed. A local headless browser smoke test was blocked by the missing Chromium executable in that environment. Actual browser and real saved-model smoke testing on my Windows laptop is still needed. The fixture tests are not gameplay research evidence.
