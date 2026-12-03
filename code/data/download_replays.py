r"""Download public Gen 9 Random Battle replays from Showdown's replay server.

How it works:
  1. search.json lists replays newest first, 51 per page.
     Adding &before=<uploadtime> gives the next 51 older ones.
  2. For each replay id, <id>.json holds the full battle (log + inputlog).
  3. Each replay is saved as data/raw/<id>.json, and one row per replay
     goes into data/raw/_index.csv (id, uploadtime, rating, players).

Polite: about 1 request per second, retries on errors, never downloads a file
twice. Resumable: if _index.csv exists, it continues from the oldest replay
already in the index, going further back in time.

Run (from code/, venv active, no Showdown server needed):
    python data\download_replays.py 100       -> 100 new replays (test)
    python data\download_replays.py 30000     -> big overnight run
Stop any time with Ctrl+C; run the same command again to continue.
"""
import csv
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

FORMAT = "gen9randombattle"
BASE = "https://replay.pokemonshowdown.com"
RAW = Path(__file__).resolve().parent / "raw"
INDEX = RAW / "_index.csv"
DELAY = 1.0  # seconds between requests
HEADERS = {"User-Agent": "AI211 course project (GIKI), replay research, ~1 req/s"}
INDEX_COLS = ["id", "uploadtime", "rating", "p1", "p2"]

session = requests.Session()
session.headers.update(HEADERS)


def get_json(url):
    """GET a URL and return parsed JSON. Waits DELAY first; retries with backoff."""
    for attempt in range(5):
        time.sleep(DELAY)
        try:
            r = session.get(url, timeout=30)
            if r.status_code == 200:
                return r.json()
            if r.status_code == 404:
                return None
            print(f"  HTTP {r.status_code} on {url}, retrying")
        except requests.RequestException as e:
            print(f"  {type(e).__name__} on {url}, retrying")
        time.sleep(5 * (attempt + 1))
    print(f"  giving up on {url}")
    return None


def read_index():
    """(number of replays in the index, smallest uploadtime or None)."""
    if not INDEX.exists():
        return 0, None
    with INDEX.open(newline="", encoding="utf-8") as f:
        times = [int(row["uploadtime"]) for row in csv.DictReader(f)]
    return len(times), (min(times) if times else None)


def main():
    target = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    RAW.mkdir(parents=True, exist_ok=True)

    new_index = not INDEX.exists()
    index_file = INDEX.open("a", newline="", encoding="utf-8")
    writer = csv.DictWriter(index_file, fieldnames=INDEX_COLS)
    if new_index:
        writer.writeheader()

    already, before = read_index()
    if before:
        when = datetime.fromtimestamp(before, timezone.utc)
        print(f"RESUMING (nothing is re-downloaded): {already} replays already saved, "
              f"continuing with ones older than {when:%Y-%m-%d %H:%M} UTC")

    saved = 0
    start = time.perf_counter()
    try:
        while saved < target:
            url = f"{BASE}/search.json?format={FORMAT}"
            if before:
                url += f"&before={before}"
            page = get_json(url)
            if not page:
                print("No more search results (or search failed). Stopping.")
                break

            for entry in page:
                if saved >= target:
                    break
                rid = entry["id"]
                out = RAW / f"{rid}.json"
                if out.exists() or entry.get("private") or entry.get("password"):
                    continue
                replay = get_json(f"{BASE}/{rid}.json")
                if replay is None:
                    continue
                out.write_text(json.dumps(replay), encoding="utf-8")
                players = entry.get("players") or ["", ""]
                writer.writerow({
                    "id": rid,
                    "uploadtime": entry["uploadtime"],
                    "rating": entry.get("rating") or "",
                    "p1": players[0] if len(players) > 0 else "",
                    "p2": players[1] if len(players) > 1 else "",
                })
                index_file.flush()
                saved += 1
                if saved % 25 == 0 or saved == target:
                    mins = (time.perf_counter() - start) / 60
                    print(f"{saved}/{target} new this run  |  {already + saved} total  "
                          f"({saved / mins:.0f} per min)")

            # Next page: replays strictly older than the last one on this page.
            # (Replays sharing that exact second can be skipped; negligible.)
            before = page[-1]["uploadtime"]
    except KeyboardInterrupt:
        print("\nStopped by Ctrl+C. Run the same command again to continue.")
    finally:
        index_file.close()

    print(f"Done: {saved} new this run, {already + saved} total in {RAW}")


if __name__ == "__main__":
    main()
