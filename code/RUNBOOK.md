# Runbook: what to do, when

*Every command we use regularly lives here, so nobody has to remember anything. Exact versions and one-time install steps are in `DEPENDENCIES.md`.*
*Paths are Hamza's laptop. Ali: replace with your own paths.*

---

## Every work session (2 terminals)

**Terminal 1: start the Showdown server (keep this window open)**
```
cd "D:\GIKI\Sem 3\AI211 ML\pokemon-showdown"
node pokemon-showdown start 8000 --no-security
```
Ready when it prints `Worker 1 now listening on 127.0.0.1:8000` (if it says `0.0.0.0`, the port `8000` is missing from the command or `config.js` wasn't edited). Browser: `http://localhost:8000`. Stop with Ctrl+C.

**Terminal 2: work on the project**
```
cd "D:\GIKI\Sem 3\AI211 ML\Project\code"
.\venv\Scripts\Activate.ps1
```
The prompt must start with `(venv)`. If it doesn't, packages go to the wrong Python.

**Shortcut: skip the activate line.** In VS Code: `Ctrl+Shift+P` → "Python: Select Interpreter" → choose `code\venv\Scripts\python.exe`. After that, every new VS Code terminal activates the venv automatically. (PyCharm: Settings → Project → Python Interpreter → add `code\venv`.)

---

## When installing a new Python package

1. Make sure the prompt shows `(venv)`
2. `pip install <package>`
3. `pip freeze | Out-File -Encoding ascii requirements.txt`
   (**not** `pip freeze > requirements.txt`: in Windows PowerShell `>` saves the file as UTF-16, which git treats as binary)
4. Add a row (package, exact version, why) to `DEPENDENCIES.md` section 3

## Saving work to GitHub (repo: `github.com/hamzi13/pokemon-showdown-bot`, private)

From the `Project` folder:
```
git add .
git status
git commit -m "short description of what changed"
git push
```
- Check `git status` before committing: no `venv/`, no data files.
- `LF will be replaced by CRLF` warnings are harmless (Windows line endings).

## When pulling Ali's changes

1. `git pull`
2. If `requirements.txt` changed: activate venv, then `pip install -r requirements.txt`

## End of a work session

1. Ctrl+C in the server window
2. Update the local project notes (progress log, roadmap ticks)
3. Commit + push (see "Saving work to GitHub" above)

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `Activate.ps1` → "running scripts is disabled on this system" | Run once: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, type `Y` |
| Bot can't connect / connection refused / `ConnectionRefusedError: [WinError 1225]` | Server window closed or not started: redo Terminal 1 |
| `ModuleNotFoundError` for an installed package | Terminal isn't in the venv: check for `(venv)` |
| Windows Firewall popup for Node | Click **Cancel** (local use still works) |
| Server says `listening on 0.0.0.0:8000` | Start command is missing the port: use `node pokemon-showdown start 8000 --no-security` (without it, Showdown's cloud-env default overrides `config.js`) |
| `requirements.txt` shows as binary in git / looks spaced out | It was saved as UTF-16 by `>`. Re-save: `pip freeze \| Out-File -Encoding ascii requirements.txt` |

---

## Scripts

| Command (from `code/`, venv active, server running) | What it does |
|---|---|
| `python experiments\first_battle.py` | Install test: two RandomPlayers play 1 battle; prints wins + battles per minute |
| `python experiments\first_battle.py 100` | Same, 100 battles (speed test) |
| `python bots\state_dump.py` | Plays 1 random battle and prints everything the bot can see each turn (needs the server). Also saved to `experiments\logs\state_dump.txt`. Add a number for more battles |
| `node data\resim\resim.js 20` | Re-simulates 20 replays in Showdown's engine (no server needed). Writes `data\processed\sim\<id>.json.gz` + `data\processed\sim_index.csv`; prints match rate. No number = all replays. Resumable (skips ones already in the index) |
| `node data\resim\resim.js --retry-failed` | Reruns only failed replays after a fix (backs up the index first) |
| `python data\download_replays.py 100` | Test: downloads 100 new public gen9randombattle replays into `data\raw\` (+ `_index.csv`). No server needed |
| `python data\download_replays.py 30000` | The big run (~39 per minute, so many hours; use a separate terminal). The number = how many **new** replays this run. Ctrl+C or sleep is safe: run the same command again and it prints `RESUMING ... N already saved` and continues further back in time. Never re-downloads a file |
| `python data\loader.py` | Rebuilds poke-env `Battle` states from re-simulated games (`data\processed\sim\`) and runs sanity checks on `gen9randombattle-2715818458` + 200 random ok battles (no server needed; optional arg = sample size) |
| `python data\build_rows.py` / `python data\build_rows.py --battle <id>` | Builds training rows (`data\processed\rows.csv.gz`) from all usable re-simulated battles (optional `N` = first N battles), or prints one battle's rows as a terminal table with no file written (`--battle <id>`). No server needed |
| `python data\build_rows.py --battle <id> --show col1,col2,...` | Prints only the requested columns for one battle (always includes `turn` and `observer`) as a terminal table with no file written. No server needed |
| `python data\build_rows.py N --out <path>` | Writes the built rows to a custom `.csv.gz` path instead of overwriting `data\processed\rows.csv.gz` (works with or without `N`). No server needed |
| `python notebooks\eda.py` | Runs exploratory data analysis on `data\processed\rows.csv.gz`, prints summary counts and sanity checks, and saves 4 greyscale PNG charts in `notebooks\figures\`. No server needed |
| `python models\train_predictor.py` | Trains baseline, logistic regression, and HistGradientBoosting opponent action predictors on `actor_rating >= 1500` rows, evaluates on validation, writes `models\results_6a.txt`, and saves models to `models\saved\`. No server needed |
| `python models\calibrate_predictor.py` | Checks validation probability calibration of `models\saved\hist_gradient_boosting.joblib`, saves `models\figures\reliability_6b.png`, tests isotonic calibration on validation half A vs half B, writes `models\results_6b.txt`, and saves the chosen final model to `models\saved\opponent_predictor.joblib`. No server needed |
| `python models\predictor.py` | Runs a self-test on 20 validation battles (`observer="p1"`) verifying `predict_opponent(battle)` matches `models\saved\opponent_predictor.joblib` predictions on `data\processed\rows.csv.gz` and prints 3 example outputs. No server needed |
| `python sim\check_opponent_stats.py` | Checks `sim\opponent_stats.py` estimates against p2's true stats on 300 random ok battles (seed 42), smoke-tests poke-env's `calculate_damage` on the first 50 battles, prints the report, and writes `sim\results_4a.txt`. No server needed |

---

## Replays (manual test download)

Run from `code/` (any terminal; no venv or server needed). `data\raw\` is gitignored.

| What | URL |
|---|---|
| List of ~51 newest public replays of a format (id, players, **rating**, uploadtime) | `https://replay.pokemonshowdown.com/search.json?format=gen9randombattle` |
| One full replay (log + inputlog + players + rating) | `https://replay.pokemonshowdown.com/<replay-id>.json` |

```
mkdir data\raw
curl.exe -o data\raw\gen9randombattle-2714165723.json https://replay.pokemonshowdown.com/gen9randombattle-2714165723.json
curl.exe -o data\raw\_search_sample.json "https://replay.pokemonshowdown.com/search.json?format=gen9randombattle"
```
- Use `curl.exe`, not `curl` (in PowerShell `curl` is an alias for a different command).
- Paging: add `&before=<uploadtime>` (the `uploadtime` of the last entry on the current page) to get the next 51 older replays. Confirmed 2026-11-18, works at least a year back.

