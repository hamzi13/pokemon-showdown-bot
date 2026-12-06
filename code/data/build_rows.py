"""Build turn-level training rows from re-simulated Showdown battles.

Reads re-simulated battle files from data/processed/sim/<battle_id>.json.gz
using loader.py and outputs one CSV row per unforced decision for each player.
Writes data/processed/rows.csv.gz by default, or prints one battle with --battle.
"""

import argparse
import csv
import gzip
import logging
import sys
import time
from pathlib import Path

import orjson
from poke_env.battle import Move, MoveCategory

# Add the code/ directory to sys.path so sibling packages import cleanly.
CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from data.loader import DATA_DIR, SIM_DIR, iter_decisions, load_ok_ids
from features.features import FEATURE_NAMES, features

DEFAULT_OUT = DATA_DIR / "processed" / "rows.csv.gz"
META_COLUMNS = [
    "battle_id",
    "turn",
    "observer",
    "observer_rating",
    "actor_rating",
    "opp_choice",
    "opp_class",
    "opp_tera",
    "observer_won",
]

# "turn" is already in META_COLUMNS, so append the remaining features after it.
ROW_FEATURE_NAMES = []
for feature_name in FEATURE_NAMES:
    if feature_name != "turn":
        ROW_FEATURE_NAMES.append(feature_name)

COLUMNS = META_COLUMNS + ROW_FEATURE_NAMES

# Silence poke-env warnings when replaying thousands of old battle logs.
QUIET_LOGGER = logging.getLogger("build_rows.poke_env")
QUIET_LOGGER.setLevel(logging.CRITICAL + 1)
QUIET_LOGGER.propagate = False
QUIET_LOGGER.addHandler(logging.NullHandler())

MOVE_CATEGORY_CACHE = {}


def add_count(counts_dict, key):
    """Increment the integer count for key inside a plain dictionary."""
    if key in counts_dict:
        counts_dict[key] += 1
    else:
        counts_dict[key] = 1


def blank_if_none(value):
    """Return an empty string when value is None so CSV cells stay clean."""
    if value is None:
        return ""
    return value


def get_move_category(move_id):
    """Look up a move's Gen 9 category and cache it to avoid repeated lookups."""
    if move_id not in MOVE_CATEGORY_CACHE:
        try:
            MOVE_CATEGORY_CACHE[move_id] = Move(move_id, gen=9).category
        except ValueError:
            MOVE_CATEGORY_CACHE[move_id] = None
    return MOVE_CATEGORY_CACHE[move_id]


def classify_choice(choice, unknown_moves):
    """Turn a Showdown choice string into (opp_class, opp_tera)."""
    if not choice:
        return None, 0

    parts = choice.split()
    if "terastallize" in parts:
        opponent_tera = 1
    else:
        opponent_tera = 0

    kind = parts[0]
    if kind == "switch":
        return "switch", opponent_tera

    if kind == "move":
        if len(parts) > 1:
            move_id = parts[1]
        else:
            move_id = ""
        move_category = get_move_category(move_id)
        if move_category is None:
            add_count(unknown_moves, move_id)
            return "unknown", opponent_tera
        if move_category == MoveCategory.STATUS:
            return "status", opponent_tera
        return "attack", opponent_tera

    # Keep any remaining non-move, non-switch choice kind as-is.
    return kind, opponent_tera


def make_empty_stats():
    """Create a plain dictionary to track summary counters and feature stats."""
    feature_stats = {}
    for name in FEATURE_NAMES:
        feature_stats[name] = {"min": None, "max": None, "sum": 0.0}

    return {
        "battles": 0,
        "total_rows": 0,
        "dropped_team_preview_ids": [],
        "empty_forced": 0,
        "empty_missing": 0,
        "class_counts": {},
        "tera_count": 0,
        "unknown_moves": {},
        "multi_unforced_turns": 0,
        "feature_stats": feature_stats,
    }


def update_feature_stats(feature_stats, battle_features):
    """Update running min, max, and sum for every feature in one row."""
    for name in FEATURE_NAMES:
        value = battle_features[name]
        entry = feature_stats[name]
        if entry["min"] is None or value < entry["min"]:
            entry["min"] = value
        if entry["max"] is None or value > entry["max"]:
            entry["max"] = value
        entry["sum"] += value


def has_team_preview_decision(players_data):
    """Return True if either player has any team-preview decision in this battle."""
    for side in ("p1", "p2"):
        for decision in players_data[side]["decisions"]:
            if decision["choice"].startswith("team"):
                return True
    return False


def count_multi_unforced_turns(players_data):
    """Count turns where either player made more than one unforced decision."""
    extra_turns = 0
    for side in ("p1", "p2"):
        unforced_per_turn = {}
        for decision in players_data[side]["decisions"]:
            if not decision["forced"]:
                add_count(unforced_per_turn, decision["turn"])
        for count in unforced_per_turn.values():
            if count > 1:
                extra_turns += 1
    return extra_turns


def build_actor_lookup(actor_decisions):
    """Map each turn to the actor's first unforced choice and record forced turns."""
    actor_choice = {}
    actor_forced_turns = set()

    for decision in actor_decisions:
        turn = decision["turn"]
        if decision["forced"]:
            actor_forced_turns.add(turn)
        else:
            if turn not in actor_choice:
                actor_choice[turn] = decision["choice"]

    return actor_choice, actor_forced_turns


def process_battle(battle_id, stats):
    """Extract observer rows (p1 then p2) for one battle, or None if dropped."""
    sim_path = SIM_DIR / f"{battle_id}.json.gz"
    with gzip.open(sim_path, "rb") as file:
        data = orjson.loads(file.read())

    # Skip the entire battle if either player has a team-preview choice (D-036).
    if has_team_preview_decision(data["players"]):
        stats["dropped_team_preview_ids"].append(battle_id)
        return None

    stats["battles"] += 1
    stats["multi_unforced_turns"] += count_multi_unforced_turns(data["players"])

    rows = []
    winner = data.get("winner")

    # Build training rows from p1's perspective first, then p2's perspective.
    for observer in ("p1", "p2"):
        if observer == "p1":
            actor = "p2"
        else:
            actor = "p1"

        observer_rating = data["players"][observer].get("rating")
        actor_rating = data["players"][actor].get("rating")
        if winner == observer:
            observer_won = 1
        elif winner in ("p1", "p2"):
            observer_won = 0
        else:
            observer_won = ""

        actor_choice, actor_forced_turns = build_actor_lookup(
            data["players"][actor]["decisions"]
        )

        # Replay the observer's stream and emit one row per unforced decision.
        for battle, decision in iter_decisions(sim_path, observer, logger=QUIET_LOGGER):
            if decision["forced"]:
                continue

            turn = decision["turn"]
            opponent_choice = actor_choice.get(turn)
            if opponent_choice is None:
                if turn in actor_forced_turns:
                    stats["empty_forced"] += 1
                else:
                    stats["empty_missing"] += 1

            opponent_class, opponent_tera = classify_choice(
                opponent_choice, stats["unknown_moves"]
            )

            # Extract all state features using the shared live/offline feature function.
            battle_features = features(battle)
            update_feature_stats(stats["feature_stats"], battle_features)

            stats["total_rows"] += 1
            add_count(stats["class_counts"], blank_if_none(opponent_class))
            stats["tera_count"] += opponent_tera

            row = [
                battle_id,
                turn,
                observer,
                blank_if_none(observer_rating),
                blank_if_none(actor_rating),
                blank_if_none(opponent_choice),
                blank_if_none(opponent_class),
                opponent_tera,
                observer_won,
            ]
            for name in ROW_FEATURE_NAMES:
                row.append(battle_features[name])
            rows.append(row)

    return rows


LEFT_ALIGN_COLUMNS = {
    "battle_id",
    "observer",
    "opp_choice",
    "opp_class",
}


def parse_show_columns(show_argument):
    """Parse --show into a column list that always starts with turn and observer."""
    if show_argument is None:
        return None

    # Always include turn and observer first so every row stays easy to read.
    selected_columns = ["turn", "observer"]
    unknown_columns = []

    for raw_name in show_argument.split(","):
        column_name = raw_name.strip()
        if not column_name:
            continue
        if column_name not in COLUMNS:
            unknown_columns.append(column_name)
        elif column_name not in selected_columns:
            selected_columns.append(column_name)

    if unknown_columns:
        bad_list = ", ".join(unknown_columns)
        raise SystemExit(f"Unknown column(s) in --show: {bad_list}")

    return selected_columns


def format_table(rows, selected_columns=None):
    """Format battle rows as an aligned text table for --battle inspection."""
    # Choose either the requested subset of columns or every column by default.
    if selected_columns is None:
        display_columns = COLUMNS
        column_indices = list(range(len(COLUMNS)))
    else:
        display_columns = selected_columns
        column_indices = []
        for column_name in display_columns:
            column_indices.append(COLUMNS.index(column_name))

    string_rows = []
    for row in rows:
        formatted_row = []
        for column_index in column_indices:
            value = row[column_index]
            if isinstance(value, float):
                formatted_row.append(f"{value:.3f}")
            else:
                formatted_row.append(str(value))
        string_rows.append(formatted_row)

    # Start column widths from header lengths, then widen to fit any cell.
    widths = []
    for column in display_columns:
        widths.append(len(column))
    for row in string_rows:
        for index, cell in enumerate(row):
            if len(cell) > widths[index]:
                widths[index] = len(cell)

    lines = []
    all_rows = [display_columns] + string_rows
    for row_index, cells in enumerate(all_rows):
        parts = []
        for index, cell in enumerate(cells):
            column_name = display_columns[index]
            if column_name in LEFT_ALIGN_COLUMNS:
                parts.append(cell.ljust(widths[index]))
            else:
                parts.append(cell.rjust(widths[index]))
        lines.append(" | ".join(parts))

        # Add a separator line right under the header row.
        if row_index == 0:
            dashes = []
            for width in widths:
                dashes.append("-" * width)
            lines.append("-+-".join(dashes))

    return "\n".join(lines)


def get_item_count(item):
    """Return the count from a (key, count) pair so dicts sort by count."""
    return item[1]


def print_summary(stats, elapsed):
    """Print dataset counts, class breakdown, feature stats, and runtime."""
    total_rows = stats["total_rows"]
    empty_total = stats["empty_forced"] + stats["empty_missing"]

    unknown_total = 0
    for count in stats["unknown_moves"].values():
        unknown_total += count

    if total_rows:
        tera_rate = stats["tera_count"] / total_rows * 100.0
    else:
        tera_rate = 0.0

    dropped_ids = stats["dropped_team_preview_ids"]
    print("\n=== Summary ===")
    print(f"battles: {stats['battles']:,}")
    print(f"total_rows: {total_rows:,}")
    print(f"dropped team-preview battles: {len(dropped_ids):,}")
    if dropped_ids:
        print(f"dropped team-preview examples: {', '.join(dropped_ids[:3])}")
    else:
        print("dropped team-preview examples: none")
    print(
        f"empty_labels: {empty_total:,} "
        f"(forced={stats['empty_forced']:,}, missing={stats['empty_missing']:,})"
    )

    print("class_counts:")
    sorted_classes = sorted(
        stats["class_counts"].items(), key=get_item_count, reverse=True
    )
    for class_name, count in sorted_classes:
        if class_name == "":
            label = "<empty>"
        else:
            label = class_name
        if total_rows:
            percent = count / total_rows * 100.0
        else:
            percent = 0.0
        print(f"  {label}: {count:,} ({percent:.2f}%)")

    print(f"opp_tera: {stats['tera_count']:,} / {total_rows:,} ({tera_rate:.2f}%)")

    if unknown_total:
        sorted_unknown = sorted(
            stats["unknown_moves"].items(), key=get_item_count, reverse=True
        )
        top_parts = []
        for move_id, count in sorted_unknown[:10]:
            top_parts.append(f"{move_id}={count}")
        top_unknown = ", ".join(top_parts)
        print(f"unknown_move_ids: {unknown_total:,} ({top_unknown})")
    else:
        print("unknown_move_ids: 0")

    print(f"turns_with_multi_unforced_decisions: {stats['multi_unforced_turns']:,}")

    # Print min, mean, and max for every extracted feature.
    print("feature_stats:")
    for name in FEATURE_NAMES:
        entry = stats["feature_stats"][name]
        if total_rows and entry["min"] is not None:
            mean_value = entry["sum"] / total_rows
            print(
                f"  {name:<20} min={entry['min']:<10.3f} "
                f"mean={mean_value:<10.3f} max={entry['max']:.3f}"
            )
        else:
            print(f"  {name:<20} min=0.000      mean=0.000      max=0.000")

    print(f"run_time: {elapsed:.2f}s")


def main():
    """Parse CLI arguments and either print one battle or write rows.csv.gz."""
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
    parser.add_argument(
        "--show",
        type=str,
        default=None,
        help="Comma-separated columns to print with --battle (always includes turn and observer).",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Optional output .csv.gz path (defaults to data/processed/rows.csv.gz).",
    )
    args = parser.parse_args()

    start_time = time.perf_counter()

    # Single-battle mode: print a readable table and summary without saving a file.
    if args.battle is not None:
        selected_columns = parse_show_columns(args.show)
        battle_id = args.battle.removesuffix(".json.gz")
        sim_path = SIM_DIR / f"{battle_id}.json.gz"
        if not sim_path.exists():
            raise SystemExit(f"Battle file not found: {sim_path}")
        stats = make_empty_stats()
        rows = process_battle(battle_id, stats)
        if rows is None:
            print("skipped: team-preview battle (D-036)")
            return
        print(format_table(rows, selected_columns))
        print_summary(stats, time.perf_counter() - start_time)
        return

    # Full or N-battle mode: stream rows directly into a gzipped CSV file.
    battle_ids = load_ok_ids()
    if args.n is not None:
        if args.n < 0:
            raise SystemExit("N must be non-negative.")
        battle_ids = battle_ids[: args.n]

    if args.out is not None:
        output_path = Path(args.out)
    else:
        output_path = DEFAULT_OUT

    output_path.parent.mkdir(parents=True, exist_ok=True)
    total_stats = make_empty_stats()
    total_battles = len(battle_ids)

    with gzip.open(output_path, "wt", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(COLUMNS)

        for index, battle_id in enumerate(battle_ids, start=1):
            rows = process_battle(battle_id, total_stats)
            if rows is not None:
                writer.writerows(rows)
            if index % 1000 == 0:
                print(f"Processed {index} / {total_battles} battles")

    elapsed = time.perf_counter() - start_time
    print(f"Wrote {total_stats['total_rows']:,} rows to {output_path}")
    print_summary(total_stats, elapsed)


if __name__ == "__main__":
    main()
