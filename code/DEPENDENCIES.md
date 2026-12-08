# Dependencies and setup log

**Rule:** every tool or package we install gets a row here with its **exact version**, so Ali can install the same thing and we never hit "works on my laptop" bugs. `requirements.txt` is the machine-readable copy of the Python table (`pip freeze | Out-File -Encoding ascii requirements.txt`).

⏳ = not installed / not checked yet.

---

## 1. System tools (installed on Windows, outside the project)

| Tool | Version | Why we need it | Where to get it | Check command |
|---|---|---|---|---|
| Python | **3.12.8** | Runs everything. poke-env needs **3.10 or newer** | python.org | `python --version` |
| pip | **26.3** | Installs Python packages | comes with Python | `pip --version` |
| Node.js | **v26.8.2** | Runs the local Pokémon Showdown server | nodejs.org | `node -v` |
| npm | **11.19.1** | Installs the server's packages | comes with Node.js | `npm -v` |
| Git | **2.54.0.windows.1** | Version control, GitHub | git-scm.com | `git --version` |

## 2. Pokémon Showdown server (local, outside the repo)

| Item | Value |
|---|---|
| Repo | `https://github.com/smogon/pokemon-showdown.git` |
| Location | `D:\GIKI\Sem 3\AI211 ML\pokemon-showdown` (next to `Project`, NOT inside it: separate git repo + huge `node_modules`) |
| Commit we use | **`f827a1d41`** (cloned 2026-11-17). Ali: after cloning run `git checkout f827a1d41` to get the identical version |
| Start command | `node pokemon-showdown start 8000 --no-security` |
| Local URL | `http://localhost:8000` (opens as `localhost.psim.us`: the official web client connected to our local server). Server prints `Worker 1 now listening on 127.0.0.1:8000` when ready |

## 3. Python packages (inside `code/venv`)

| Package | Version | Why |
|---|---|---|
| certifi | 2026.10.23 | sub-dependency (installed automatically) |
| charset-normalizer | 3.5.2 | sub-dependency (installed automatically) |
| cloudpickle | 3.1.2 | sub-dependency (installed automatically) |
| contourpy | 1.4.0 | sub-dependency (matplotlib dependency) |
| cycler | 0.12.1 | sub-dependency (matplotlib dependency) |
| Farama-Notifications | 0.0.6 | sub-dependency (installed automatically) |
| fonttools | 4.69.1 | sub-dependency (matplotlib dependency) |
| gymnasium | 1.4.0 | RL environment interface (poke-env dependency; stretch RL goal) |
| idna | 3.20 | sub-dependency (installed automatically) |
| **joblib** | 1.6.0 | Saving and loading trained scikit-learn models |
| kiwisolver | 1.5.1 | sub-dependency (matplotlib dependency) |
| **matplotlib** | 3.11.2 | Plotting EDA charts and model evaluation figures |
| narwhals | 2.30.0 | sub-dependency (scikit-learn dependency) |
| numpy | 2.5.5 | Arrays/maths (poke-env dependency; we use it too) |
| orjson | 3.13.0 | Fast JSON parsing (poke-env dependency) |
| packaging | 26.4 | sub-dependency (matplotlib dependency) |
| **pandas** | 3.1.2 | Tabular data loading and EDA on `rows.csv.gz` |
| pettingzoo | 1.27.0 | Multi-agent RL interface (poke-env dependency) |
| pillow | 13.0.0 | sub-dependency (matplotlib dependency) |
| **poke_env** | 0.17.0 | Bot framework: connects to Showdown, tracks battle state, baseline bots |
| pyparsing | 3.3.3 | sub-dependency (matplotlib dependency) |
| python-dateutil | 4.0.0 | sub-dependency (pandas/matplotlib dependency) |
| requests | 2.34.2 | HTTP requests (poke-env dependency; we will use it to download replays) |
| **scikit-learn** | 1.9.1 | Opponent action prediction models, preprocessing, and metrics |
| scipy | 1.18.1 | sub-dependency (scikit-learn dependency) |
| tabulate | 0.10.0 | Pretty tables (poke-env dependency) |
| threadpoolctl | 3.8.0 | sub-dependency (scikit-learn dependency) |
| typing_extensions | 4.16.0 | sub-dependency (installed automatically) |
| tzdata | 2026.6 | sub-dependency (pandas dependency) |
| urllib3 | 2.8.0 | sub-dependency (installed automatically) |
| websockets | 16.1.1 | Live connection to the Showdown server (poke-env dependency) |

*Installed 2026-11-18 with `pip install poke-env` (everything except poke-env came in automatically as its dependencies). Added `pandas` (3.1.2) and `matplotlib` (3.11.2) + their sub-dependencies on 2026-12-04. Added `scikit-learn` (1.9.1) and `joblib` (1.6.0) + their sub-dependencies on 2026-12-07.*

*The venv's own pip is 24.3.1 (bundled with Python 3.12.8); pip suggests upgrading, not needed.*

## 4. Setup steps on Windows (exact commands that worked)

**New laptop, in this order:** 4.0 tools → 4.1 repo → 4.2 server → 4.3 Python → 4.4 check everything works → 4.5 replay data. About 30 to 45 minutes.

The commands below use Hamza's folder `D:\GIKI\Sem 3\AI211 ML`. Use your own parent folder instead; the only rule is that `Project` and `pokemon-showdown` sit **side by side** in it:
```
<your folder>\
  Project\            <- this repo
  pokemon-showdown\   <- the Showdown server (separate repo, NOT inside Project)
```

### 4.0 Install the tools (once)
- **Python 3.12** from python.org. In the installer, tick **"Add python.exe to PATH"** on the first screen.
- **Node.js** (LTS) from nodejs.org, default options.
- **Git** from git-scm.com, default options.
- Close and reopen PowerShell, then check each with the commands in section 1 (any version at least as new as ours is fine).

### 4.1 Get the repo (once)
The repo is **private**: first accept the GitHub invite (email or github.com notifications). Then in PowerShell, inside your parent folder:
```
git clone https://github.com/hamzi13/pokemon-showdown-bot.git Project
```
The first time, Git opens a browser window to sign in to GitHub: sign in with the account that was invited. (A "Repository not found" error means the invite wasn't accepted yet or you signed in with another account.)

### 4.2 Showdown server (PowerShell)
```
cd "D:\GIKI\Sem 3\AI211 ML"
git clone https://github.com/smogon/pokemon-showdown.git
cd pokemon-showdown
git checkout f827a1d41
npm install
copy config\config-example.js config\config.js
```
Then open `config\config.js`, find `exports.bindaddress = '0.0.0.0';` and change it to `exports.bindaddress = '127.0.0.1';` (server only accepts connections from this laptop). Start:
```
node pokemon-showdown start 8000 --no-security
```
- **The port `8000` in the command is required.** Without a port, Showdown runs its `cloud-env` helper, whose default `IP: '0.0.0.0'` overrides `config.js` (found in `server/sockets.ts` + `node_modules/cloud-env`, 2026-11-18). With the port, our `127.0.0.1` is used.
- `npm install` shows yellow warnings: normal. Only red `ERR!` lines matter.
- Windows Firewall popup for Node: click **Cancel** (local traffic still works). With `bindaddress = '127.0.0.1'` + the port in the start command, the server isn't reachable from other machines anyway.
- The server runs only while that PowerShell window stays open. Stop it with Ctrl+C.
- Check: open `http://localhost:8000` → Showdown loads, lobby shows "0 users / Only guests".

### 4.3 Python venv + packages (PowerShell, inside `Project\code`)
```
cd "D:\GIKI\Sem 3\AI211 ML\Project\code"
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
- `requirements.txt` already lists every package with its exact version, so this one command installs the identical set.
- If activation says "running scripts is disabled": `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, type `Y`.

**Note on multiple Pythons (Windows):** `where.exe python` may list two entries. The real one is `C:\Users\<you>\AppData\Local\Programs\Python\Python312\python.exe`. The other one, `...\AppData\Local\Microsoft\WindowsApps\python.exe`, is only a Microsoft Store shortcut and can be ignored as long as the real Python is listed **first**.

### 4.4 Check that everything works
1. Terminal 1: start the server (`node pokemon-showdown start 8000 --no-security` inside `pokemon-showdown`). Wait for `listening on 127.0.0.1:8000`.
2. Terminal 2: in `Project\code` with the venv active: `python experiments\first_battle.py 100`
3. Expected: `Battles finished: 100` and a speed of a few hundred battles per minute. If yes, the setup is identical to Hamza's.

### 4.5 Replay data (not in git)
Downloaded replays live in `code\data\raw\`, which is gitignored (too big for GitHub). Either copy the folder from the team's Google Drive, or download your own: `python data\download_replays.py 100` (from `code\`, venv active; see `RUNBOOK.md`).

## 5. Change log

| Date | Change |
|---|---|
| 2026-11-17 | File created |
| 2026-11-17 | System tools checked on Hamza's laptop (all already installed; nothing new needed) |
| 2026-11-17 | Showdown server cloned at commit `f827a1d41`, running on localhost:8000 |
| 2026-11-18 | venv created in `code/venv`; poke-env 0.17.0 + dependencies installed; `requirements.txt` written (converted from UTF-16 to plain text) |
| 2026-11-18 | Setup section rewritten as one ordered path for a new laptop: tool installs, private-repo sign-in, folder layout, final check (4.4), replay data (4.5) |
| 2026-12-04 | Installed `pandas` 3.1.2 and `matplotlib` 3.11.2 in `code/venv`; updated `requirements.txt` |
| 2026-12-07 | Installed `scikit-learn` 1.9.1 and `joblib` 1.6.0 (+ sub-dependencies) in `code/venv`; updated `requirements.txt` |
