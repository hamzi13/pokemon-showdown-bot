"""Reusable local Pokemon Showdown battle harness for head-to-head bot evaluation.

Runs n_battles between any two poke-env Player instances on the local server
(gen9randombattle by default), writes one row per finished battle to a CSV file,
and returns a plain summary dict with wins, ties, win rate, turns, and timing.
"""

import asyncio
import csv
import random
import string
import time
from pathlib import Path

from poke_env.ps_client.account_configuration import AccountConfiguration
from poke_env.ps_client.server_configuration import LocalhostServerConfiguration

# Match the exact local server and format already established in first_battle.py.
BATTLE_FORMAT = "gen9randombattle"
SERVER_CONFIGURATION = LocalhostServerConfiguration
DEFAULT_MAX_CONCURRENT_BATTLES = 1

CSV_COLUMNS = [
    "battle_index",
    "battle_tag",
    "bot1",
    "bot2",
    "winner",
    "turns",
    "duration_sec",
]

# Incrementing counter keeps usernames unique even when created in the same millisecond.
ACCOUNT_COUNTER = 0


def make_unique_account(base_name):
    """Build a valid Showdown account with a unique username (at most 18 characters)."""
    global ACCOUNT_COUNTER
    ACCOUNT_COUNTER += 1

    # Keep only letters and digits because Showdown strips punctuation from user IDs.
    clean_chars = []
    for character in base_name:
        if character.isalnum():
            clean_chars.append(character)
    prefix = "".join(clean_chars)[:10]
    if not prefix:
        prefix = "Bot"

    # Combine a random 4-character tag and the counter so rapid re-runs never collide.
    alphabet = string.ascii_lowercase + string.digits
    random_tag = "".join(random.choices(alphabet, k=4))
    suffix = f"{random_tag}{ACCOUNT_COUNTER}"
    username = f"{prefix[:18 - len(suffix)]}{suffix}"
    return AccountConfiguration(username, None)


def resolve_bot_names(bot1, bot2, bot1_name, bot2_name):
    """Pick clean, distinct display names for CSV rows and summary tables."""
    name1 = bot1_name if bot1_name else type(bot1).__name__
    name2 = bot2_name if bot2_name else type(bot2).__name__

    # Distinguish mirror matches (e.g. RandomPlayer vs RandomPlayer) in the winner column.
    if name1 == name2:
        name1 = f"{name1} (1)"
        name2 = f"{name2} (2)"
    return name1, name2


def collect_battle_rows(bot1, bot1_name, bot2_name, finished_tags, battle_durations):
    """Build one CSV row dict per finished battle in completion order."""
    # Include any finished battle not already in finished_tags as a safety net.
    ordered_tags = list(finished_tags)
    seen_tags = set(ordered_tags)
    for battle_tag, battle in bot1.battles.items():
        if battle.finished and battle_tag not in seen_tags:
            ordered_tags.append(battle_tag)
            seen_tags.add(battle_tag)

    rows = []
    for index, battle_tag in enumerate(ordered_tags, start=1):
        battle = bot1.battles[battle_tag]
        if battle.won is True:
            winner = bot1_name
        elif battle.lost is True:
            winner = bot2_name
        else:
            winner = "tie"

        duration_sec = battle_durations.get(battle_tag, 0.0)
        rows.append(
            {
                "battle_index": index,
                "battle_tag": battle_tag,
                "bot1": bot1_name,
                "bot2": bot2_name,
                "winner": winner,
                "turns": int(battle.turn),
                "duration_sec": round(duration_sec, 4),
            }
        )
    return rows


def write_results_csv(rows, output_csv):
    """Write per-battle result rows to disk, creating parent folders if needed."""
    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def build_summary(rows, bot1_name, bot2_name, total_elapsed_sec):
    """Aggregate per-battle rows into a single matchup summary dict."""
    bot1_wins = 0
    bot2_wins = 0
    ties = 0
    total_turns = 0
    total_duration_sec = 0.0

    for row in rows:
        if row["winner"] == bot1_name:
            bot1_wins += 1
        elif row["winner"] == bot2_name:
            bot2_wins += 1
        else:
            ties += 1
        total_turns += row["turns"]
        total_duration_sec += row["duration_sec"]

    finished_count = len(rows)
    if finished_count > 0:
        bot1_win_rate = bot1_wins / finished_count
        avg_turns = total_turns / finished_count
        avg_duration_sec = total_duration_sec / finished_count
    else:
        bot1_win_rate = 0.0
        avg_turns = 0.0
        avg_duration_sec = 0.0

    return {
        "bot1": bot1_name,
        "bot2": bot2_name,
        "n_battles": finished_count,
        "bot1_wins": bot1_wins,
        "bot2_wins": bot2_wins,
        "ties": ties,
        "bot1_win_rate": bot1_win_rate,
        "avg_turns": avg_turns,
        "avg_duration_sec": avg_duration_sec,
        "total_elapsed_sec": total_elapsed_sec,
    }


async def close_players(bot1, bot2):
    """Close both players' websocket listeners if they were opened."""
    if bot1.ps_client.websocket is not None:
        await bot1.ps_client.stop_listening()
    if bot2.ps_client.websocket is not None:
        await bot2.ps_client.stop_listening()


async def run_matchup(
    bot1,
    bot2,
    n_battles,
    output_csv=None,
    bot1_name=None,
    bot2_name=None,
    stop_clients=False,
    progress_every=25,
):
    """Play n_battles between any two poke-env Players, save CSV, and return summary."""
    if n_battles <= 0:
        raise ValueError("n_battles must be a positive integer.")
    if bot1.format != bot2.format:
        raise ValueError(
            f"Bots use different formats: {bot1.format} vs {bot2.format}"
        )

    name1, name2 = resolve_bot_names(bot1, bot2, bot1_name, bot2_name)

    # Clear any finished battles from earlier runs so results stay strictly isolated.
    bot1.reset_battles()
    bot2.reset_battles()

    # Track per-battle wall-clock timing by wrapping poke-env's battle start/end hooks.
    # Timing note: when max_concurrent_battles == 1, battles run sequentially so
    # duration_sec is one battle's pure wall-clock time. When max_concurrent_battles > 1,
    # multiple battles share the same event loop and Showdown server, so each battle's
    # duration_sec includes time spent waiting while other battles take turns (individual
    # durations appear longer and can sum above total_elapsed_sec, even though overall
    # battles-per-minute throughput is higher).
    battle_start_times = {}
    battle_durations = {}
    finished_tags = []

    original_create_battle = bot1._create_battle
    original_finished_callback = bot1._battle_finished_callback

    async def timed_create_battle(split_message):
        battle = await original_create_battle(split_message)
        if battle.battle_tag not in battle_start_times:
            battle_start_times[battle.battle_tag] = time.perf_counter()
        return battle

    def timed_finished_callback(battle):
        end_time = time.perf_counter()
        battle_tag = battle.battle_tag
        if battle_tag not in battle_durations:
            start_time = battle_start_times.get(battle_tag, end_time)
            battle_durations[battle_tag] = end_time - start_time
            finished_tags.append(battle_tag)
            done_count = len(finished_tags)
            if progress_every > 0 and (
                done_count % progress_every == 0 or done_count == n_battles
            ):
                print(f"  [{name1} vs {name2}] Finished {done_count} / {n_battles} battles")
        original_finished_callback(battle)

    bot1._create_battle = timed_create_battle
    bot1._battle_finished_callback = timed_finished_callback

    # Run all battles and always restore the original hooks (and optionally close sockets).
    matchup_start = time.perf_counter()
    try:
        await bot1.battle_against(bot2, n_battles=n_battles)
    finally:
        bot1._create_battle = original_create_battle
        bot1._battle_finished_callback = original_finished_callback
        if stop_clients:
            await close_players(bot1, bot2)
    total_elapsed_sec = time.perf_counter() - matchup_start

    rows = collect_battle_rows(bot1, name1, name2, finished_tags, battle_durations)
    if output_csv is not None:
        write_results_csv(rows, output_csv)

    return build_summary(rows, name1, name2, total_elapsed_sec)


def run_matchup_sync(
    bot1,
    bot2,
    n_battles,
    output_csv=None,
    bot1_name=None,
    bot2_name=None,
    stop_clients=True,
    progress_every=25,
):
    """Synchronous wrapper around run_matchup for callers outside an async loop."""
    return asyncio.run(
        run_matchup(
            bot1,
            bot2,
            n_battles=n_battles,
            output_csv=output_csv,
            bot1_name=bot1_name,
            bot2_name=bot2_name,
            stop_clients=stop_clients,
            progress_every=progress_every,
        )
    )
