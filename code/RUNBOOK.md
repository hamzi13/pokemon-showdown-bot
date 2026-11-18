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
| Bot can't connect / connection refused | Server window closed or not started: redo Terminal 1 |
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
- Paging past the newest 51 results: ⚠️ not confirmed yet (roadmap 3.1).

