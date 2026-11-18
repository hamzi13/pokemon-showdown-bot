# Pokémon Showdown Bot (AI211 course project)

Expectimax search with a learned opponent model, playing Gen 9 Random Battles on a local Pokémon Showdown server.
Hamza Hasan Khan (2025260) · Ali Ibrahim (2025112)

## Setup
- **`RUNBOOK.md`**: what to run every session (server, venv) + troubleshooting
- **`DEPENDENCIES.md`**: exact versions of every tool and package + one-time Windows setup steps

## Layout
| Folder | What goes in it |
|---|---|
| `bots/` | Player classes: baselines, greedy, expectimax, Bots A / B / C |
| `sim/` | Type chart, damage estimator, turn simulator |
| `data/` | Replay downloader + parser (raw and processed data are NOT committed) |
| `features/` | The shared feature function, used for replays AND live battles |
| `models/` | Training scripts for the opponent predictor and win probability model |
| `experiments/` | Battle harness, result CSVs, charts |
| `notebooks/` | EDA and analysis |
