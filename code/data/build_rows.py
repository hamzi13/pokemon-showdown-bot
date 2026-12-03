"""Build turn-level training rows from re-simulated battles.

Run from `code/` (venv active, no Showdown server needed):
    python data\\build_rows.py --battle gen9randombattle-2715818458
    python data\\build_rows.py 100
    python data\\build_rows.py
"""

from __future__ import annotations

import argparse
import csv
import gzip
import logging
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import orjson
from poke_env.battle import Move, MoveCategory

try:
    from data.loader import DATA_DIR, SIM_DIR, iter_decisions, load_ok_ids
except ImportError:
    from loader import DATA_DIR, SIM_DIR, iter_decisions, load_ok_ids

DEFAULT_OUT = DATA_DIR / "processed" / "rows.csv.gz"
COLUMNS = [
    "battle_id",
    "turn",
    "observer",
    "observer_rating",
    "actor_rating",
    "opp_choice",
    "opp_class",
    "opp_tera",
    "observer_won",
    "my_hp",
    "opp_hp",
]

_QUIET_LOGGER = logging.getLogger("build_rows.poke_env")
_QUIET_LOGGER.setLevel(logging.CRITICAL + 1)
_QUIET_LOGGER.propagate = False
_QUIET_LOGGER.addHandler(logging.NullHandler())

_MOVE_CATEGORY_CACHE: Dict[str, Optional[MoveCategory]] = {}


def _get_move_category(move_id: str) -> Optional[MoveCategory]:
    if move_id not in _MOVE_CATEGORY_CACHE:
        try:
            _MOVE_CATEGORY_CACHE[move_id] = Move(move_id, gen=9).category
        except Exception:
            _MOVE_CATEGORY_CACHE[move_id] = None
    return _MOVE_CATEGORY_CACHE[move_id]


def classify(
    choice: Optional[str],
    unknown_moves: Optional[Counter[str]] = None,
) -> Tuple[Optional[str], int]:
    """Classify a Showdown decision choice into (opp_class, opp_tera)."""
    if not choice:
        return None, 0
    parts = choice.split()
    opp_tera = 1 if "terastallize" in parts else 0
    kind = parts[0]
    if kind == "switch":
        return "switch", opp_tera
    if kind == "move":
        move_id = parts[1] if len(parts) > 1 else ""
        cat = _get_move_category(move_id)
        if cat is None:
            if unknown_moves is not None:
                unknown_moves[move_id] += 1
            return "unknown", opp_tera
        return ("status" if cat == MoveCategory.STATUS else "attack"), opp_tera
    return kind, opp_tera


def _new_stats() -> Dict[str, Any]:
    return {
        "battles": 0,
        "total_rows": 0,
        "empty_forced": 0,
        "empty_missing": 0,
        "class_counts": Counter(),
        "tera_count": 0,
        "unknown_moves": Counter(),
        "multi_unforced_turns": 0,
    }


def _merge_stats(dst: Dict[str, Any], src: Dict[str, Any]) -> None:
    dst["battles"] += src["battles"]
    dst["total_rows"] += src["total_rows"]
    dst["empty_forced"] += src["empty_forced"]
    dst["empty_missing"] += src["empty_missing"]
    dst["class_counts"] += src["class_counts"]
    dst["tera_count"] += src["tera_count"]
    dst["unknown_moves"] += src["unknown_moves"]
    dst["multi_unforced_turns"] += src["multi_unforced_turns"]


def process_battle(battle_id: str) -> Tuple[List[List[Any]], Dict[str, Any]]:
    """Extract observer rows and summary stats for one re-simulated battle."""
    sim_path = SIM_DIR / f"{battle_id}.json.gz"
    with gzip.open(sim_path, "rb") as f:
        data = orjson.loads(f.read())

    stats = _new_stats()
    stats["battles"] = 1
    rows: List[List[Any]] = []
    winner = data.get("winner")

    # Count turns where a side had more than one unforced decision.
    for side in ("p1", "p2"):
        unforced_per_turn: Counter[int] = Counter()
        for x in data["players"][side]["decisions"]:
            if not x["forced"]:
                unforced_per_turn[x["turn"]] += 1
        stats["multi_unforced_turns"] += sum(
            1 for cnt in unforced_per_turn.values() if cnt > 1
        )

    for observer in ("p1", "p2"):
        actor = "p2" if observer == "p1" else "p1"
        obs_rating = data["players"][observer].get("rating")
        act_rating = data["players"][actor].get("rating")
        obs_won: Any = 1 if winner == observer else (0 if winner in ("p1", "p2") else "")

        actor_choice: Dict[int, str] = {}
        actor_forced_turns: set[int] = set()
        for x in data["players"][actor]["decisions"]:
            if x["forced"]:
                actor_forced_turns.add(x["turn"])
            else:
                actor_choice.setdefault(x["turn"], x["choice"])

        for battle, d in iter_decisions(sim_path, observer, logger=_QUIET_LOGGER):
            if d["forced"]:
                continue

            turn = d["turn"]
            opp_choice = actor_choice.get(turn)
            if opp_choice is None:
                if turn in actor_forced_turns:
                    stats["empty_forced"] += 1
                else:
                    stats["empty_missing"] += 1

            opp_class, opp_tera = classify(opp_choice, stats["unknown_moves"])
            my_hp = battle.active_pokemon.current_hp_fraction if battle.active_pokemon else 0
            opp_hp = (
                battle.opponent_active_pokemon.current_hp_fraction
                if battle.opponent_active_pokemon
                else 0
            )

            stats["total_rows"] += 1
            stats["class_counts"][opp_class if opp_class is not None else ""] += 1
            stats["tera_count"] += opp_tera

            rows.append(
                [
                    battle_id,
                    turn,
                    observer,
                    "" if obs_rating is None else obs_rating,
                    "" if act_rating is None else act_rating,
                    "" if opp_choice is None else opp_choice,
                    "" if opp_class is None else opp_class,
                    opp_tera,
                    obs_won,
                    my_hp,
                    opp_hp,
                ]
            )

    return rows, stats


def _process_batch(battle_ids: Sequence[str]) -> Tuple[List[List[Any]], Dict[str, Any]]:
    batch_rows: List[List[Any]] = []
    batch_stats = _new_stats()
    for bid in battle_ids:
        rows, st = process_battle(bid)
        batch_rows.extend(rows)
        _merge_stats(batch_stats, st)
    return batch_rows, batch_stats


def _format_table(rows: Sequence[Sequence[Any]]) -> str:
    str_rows: List[List[str]] = []
    for r in rows:
        formatted = []
        for idx, val in enumerate(r):
            if idx in (9, 10) and isinstance(val, float):
                formatted.append(f"{val:.3f}")
            else:
                formatted.append(str(val))
        str_rows.append(formatted)

    widths = [len(col) for col in COLUMNS]
    for r in str_rows:
        for i, cell in enumerate(r):
            if len(cell) > widths[i]:
                widths[i] = len(cell)

    right_align = {1, 3, 4, 7, 8, 9, 10}

    def fmt_row(cells: Sequence[str]) -> str:
        parts = []
        for i, c in enumerate(cells):
            parts.append(c.rjust(widths[i]) if i in right_align else c.ljust(widths[i]))
        return " | ".join(parts)

    lines = [
        fmt_row(COLUMNS),
        "-+-".join("-" * w for w in widths),
    ]
    lines.extend(fmt_row(r) for r in str_rows)
    return "\n".join(lines)


def _print_summary(stats: Dict[str, Any], elapsed: float) -> None:
    total_rows = stats["total_rows"]
    empty_total = stats["empty_forced"] + stats["empty_missing"]
    unknown_total = sum(stats["unknown_moves"].values())
    tera_rate = (stats["tera_count"] / total_rows * 100.0) if total_rows else 0.0

    print("\n=== Summary ===")
    print(f"battles: {stats['battles']:,}")
    print(f"total_rows: {total_rows:,}")
    print(
        f"empty_labels: {empty_total:,} "
        f"(forced={stats['empty_forced']:,}, missing={stats['empty_missing']:,})"
    )
    print("class_counts:")
    for cls, cnt in stats["class_counts"].most_common():
        label = cls if cls != "" else "<empty>"
        pct = (cnt / total_rows * 100.0) if total_rows else 0.0
        print(f"  {label}: {cnt:,} ({pct:.2f}%)")
    print(f"opp_tera: {stats['tera_count']:,} / {total_rows:,} ({tera_rate:.2f}%)")
    if unknown_total:
        top_unknown = ", ".join(
            f"{m}={c}" for m, c in stats["unknown_moves"].most_common(10)
        )
        print(f"unknown_move_ids: {unknown_total:,} ({top_unknown})")
    else:
        print("unknown_move_ids: 0")
    print(f"turns_with_multi_unforced_decisions: {stats['multi_unforced_turns']:,}")
    print(f"run_time: {elapsed:.2f}s")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build turn-level dataset rows from re-simulated Showdown battles."
    )
    parser.add_argument(
        "n",
        nargs="?",
        type=int,
        default=None,
        help="Optional number of usable battles to process (default: all).",
    )
    parser.add_argument(
        "--battle",
        type=str,
        default=None,
        help="Process a single battle ID and print its rows as a table (no file written).",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()

    if args.battle is not None:
        battle_id = args.battle.removesuffix(".json.gz")
        sim_path = SIM_DIR / f"{battle_id}.json.gz"
        if not sim_path.exists():
            raise SystemExit(f"Battle file not found: {sim_path}")
        rows, stats = process_battle(battle_id)
        print(_format_table(rows))
        _print_summary(stats, time.perf_counter() - t0)
        return

    battle_ids = load_ok_ids()
    if args.n is not None:
        if args.n < 0:
            raise SystemExit("N must be non-negative.")
        battle_ids = battle_ids[: args.n]

    DEFAULT_OUT.parent.mkdir(parents=True, exist_ok=True)
    total_stats = _new_stats()

    with gzip.open(DEFAULT_OUT, "wt", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(COLUMNS)

        if len(battle_ids) <= 50:
            for bid in battle_ids:
                rows, st = process_battle(bid)
                writer.writerows(rows)
                _merge_stats(total_stats, st)
        else:
            batch_size = 100
            batches = [
                battle_ids[i : i + batch_size]
                for i in range(0, len(battle_ids), batch_size)
            ]
            max_workers = min(16, os.cpu_count() or 1)
            with ProcessPoolExecutor(max_workers=max_workers) as pool:
                for rows, st in pool.map(_process_batch, batches):
                    writer.writerows(rows)
                    _merge_stats(total_stats, st)

    elapsed = time.perf_counter() - t0
    print(f"Wrote {total_stats['total_rows']:,} rows to {DEFAULT_OUT}")
    _print_summary(total_stats, elapsed)


if __name__ == "__main__":
    main()
