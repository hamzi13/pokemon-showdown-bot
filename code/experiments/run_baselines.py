"""Round-robin baseline runner for poke-env's three built-in Showdown bots.

Pits RandomPlayer, MaxBasePowerPlayer, and SimpleHeuristicsPlayer against each
other on our local Showdown server (gen9randombattle). Saves one CSV per pair
plus a formatted summary table and 3x3 win-rate matrix in the output folder.
"""

import argparse
import asyncio
import sys
import time
from pathlib import Path

from poke_env.player import MaxBasePowerPlayer, RandomPlayer, SimpleHeuristicsPlayer
from tabulate import tabulate

# Add code/ to sys.path so experiments.battle_harness imports cleanly from any folder.
CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from experiments.battle_harness import (
    BATTLE_FORMAT,
    DEFAULT_MAX_CONCURRENT_BATTLES,
    SERVER_CONFIGURATION,
    make_unique_account,
    run_matchup,
)

DEFAULT_BATTLES = 200
# .gitignore already ignores code/experiments/results/*.csv while keeping summary .txt files clean.
DEFAULT_OUTPUT_DIR = CODE_DIR / "experiments" / "results"
SUMMARY_FILENAME = "baseline_summary.txt"

BOT_ORDER = [
    "RandomPlayer",
    "MaxBasePowerPlayer",
    "SimpleHeuristicsPlayer",
]

BASELINE_PAIRS = [
    ("MaxBasePowerPlayer", "RandomPlayer", "maxbasepower_vs_random.csv"),
    ("SimpleHeuristicsPlayer", "RandomPlayer", "simpleheuristics_vs_random.csv"),
    (
        "SimpleHeuristicsPlayer",
        "MaxBasePowerPlayer",
        "simpleheuristics_vs_maxbasepower.csv",
    ),
]


def parse_args():
    """Parse command-line options for battle count, output folder, and concurrency."""
    parser = argparse.ArgumentParser(
        description="Run round-robin baseline matches between poke-env's 3 built-in bots."
    )
    parser.add_argument(
        "--battles",
        type=int,
        default=DEFAULT_BATTLES,
        help=f"Number of battles to run per pair (default: {DEFAULT_BATTLES}).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(DEFAULT_OUTPUT_DIR),
        help=f"Directory for per-pair CSVs and summary table (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--max-concurrent",
        type=int,
        default=DEFAULT_MAX_CONCURRENT_BATTLES,
        help="Concurrent battles per pair (default: 1 for exact sequential battle timing).",
    )
    return parser.parse_args()


def create_baseline_bot(bot_name, max_concurrent_battles):
    """Instantiate one built-in poke-env bot with a unique local server account."""
    account = make_unique_account(bot_name)
    if bot_name == "RandomPlayer":
        return RandomPlayer(
            account_configuration=account,
            battle_format=BATTLE_FORMAT,
            server_configuration=SERVER_CONFIGURATION,
            max_concurrent_battles=max_concurrent_battles,
        )
    if bot_name == "MaxBasePowerPlayer":
        return MaxBasePowerPlayer(
            account_configuration=account,
            battle_format=BATTLE_FORMAT,
            server_configuration=SERVER_CONFIGURATION,
            max_concurrent_battles=max_concurrent_battles,
        )
    if bot_name == "SimpleHeuristicsPlayer":
        return SimpleHeuristicsPlayer(
            account_configuration=account,
            battle_format=BATTLE_FORMAT,
            server_configuration=SERVER_CONFIGURATION,
            max_concurrent_battles=max_concurrent_battles,
        )
    raise ValueError(f"Unknown baseline bot name: {bot_name}")


def format_pairwise_table(summaries):
    """Render the pairwise matchup stats as a clean Markdown-style table."""
    headers = [
        "Matchup",
        "Battles",
        "Bot 1 Wins",
        "Bot 2 Wins",
        "Ties",
        "Bot 1 Win %",
        "Avg Turns",
        "Avg Time (s)",
        "Total (s)",
    ]
    table_rows = []
    for summary in summaries:
        matchup_label = f"{summary['bot1']} vs {summary['bot2']}"
        win_pct = f"{summary['bot1_win_rate'] * 100:.1f}%"
        table_rows.append(
            [
                matchup_label,
                summary["n_battles"],
                summary["bot1_wins"],
                summary["bot2_wins"],
                summary["ties"],
                win_pct,
                f"{summary['avg_turns']:.1f}",
                f"{summary['avg_duration_sec']:.3f}",
                f"{summary['total_elapsed_sec']:.1f}",
            ]
        )
    return tabulate(
        table_rows, headers=headers, tablefmt="github", disable_numparse=True
    )


def format_winrate_matrix(summaries):
    """Render a 3x3 matrix showing Row Bot win % against Column Bot."""
    # Record both directions of every pair using exact win counts (safe even with ties).
    win_rates = {}
    for summary in summaries:
        bot1 = summary["bot1"]
        bot2 = summary["bot2"]
        total = summary["n_battles"]
        if total > 0:
            win_rates[(bot1, bot2)] = summary["bot1_wins"] / total
            win_rates[(bot2, bot1)] = summary["bot2_wins"] / total
        else:
            win_rates[(bot1, bot2)] = 0.0
            win_rates[(bot2, bot1)] = 0.0

    headers = ["Row \\ Col"] + BOT_ORDER
    matrix_rows = []
    for row_bot in BOT_ORDER:
        row_cells = [row_bot]
        for col_bot in BOT_ORDER:
            if row_bot == col_bot:
                row_cells.append("---")
            else:
                rate = win_rates[(row_bot, col_bot)]
                row_cells.append(f"{rate * 100:.1f}%")
        matrix_rows.append(row_cells)
    return tabulate(matrix_rows, headers=headers, tablefmt="github")


def build_report(summaries, n_battles, max_concurrent_battles, total_wall_sec):
    """Combine header info, pairwise table, 3x3 matrix, and overall averages."""
    total_battles = 0
    weighted_turns = 0.0
    weighted_duration = 0.0
    for summary in summaries:
        count = summary["n_battles"]
        total_battles += count
        weighted_turns += summary["avg_turns"] * count
        weighted_duration += summary["avg_duration_sec"] * count

    if total_battles > 0:
        overall_avg_turns = weighted_turns / total_battles
        overall_avg_duration = weighted_duration / total_battles
    else:
        overall_avg_turns = 0.0
        overall_avg_duration = 0.0

    lines = [
        "=== Baseline Round-Robin Summary ===",
        f"Format: {BATTLE_FORMAT} | Battles per pair: {n_battles} | Max concurrent: {max_concurrent_battles}",
        "",
        "Pairwise Matchup Summary:",
        format_pairwise_table(summaries),
        "",
        "3x3 Win-Rate Matrix (Row Bot win % against Column Bot):",
        format_winrate_matrix(summaries),
        "",
        f"Overall battles finished : {total_battles}",
        f"Overall avg turns        : {overall_avg_turns:.1f}",
        f"Overall avg battle time  : {overall_avg_duration:.3f} s",
        f"Total wall-clock time    : {total_wall_sec:.1f} s",
    ]
    return "\n".join(lines)


async def run_all_baselines(n_battles, output_dir, max_concurrent_battles):
    """Run all three baseline pairs, save per-pair CSVs, and write the summary report."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Print progress more often on small smoke tests, and every 25 battles on large runs.
    progress_every = 25 if n_battles >= 25 else max(1, n_battles)

    summaries = []
    saved_csvs = []
    overall_start = time.perf_counter()

    for pair_index, (bot1_name, bot2_name, csv_name) in enumerate(
        BASELINE_PAIRS, start=1
    ):
        print(
            f"\nPair {pair_index} / {len(BASELINE_PAIRS)}: "
            f"{bot1_name} vs {bot2_name} ({n_battles} battles)"
        )
        bot1 = create_baseline_bot(bot1_name, max_concurrent_battles)
        bot2 = create_baseline_bot(bot2_name, max_concurrent_battles)
        csv_path = output_path / csv_name

        # stop_clients=True closes both local websocket connections cleanly after each pair.
        summary = await run_matchup(
            bot1,
            bot2,
            n_battles=n_battles,
            output_csv=csv_path,
            bot1_name=bot1_name,
            bot2_name=bot2_name,
            stop_clients=True,
            progress_every=progress_every,
        )
        summaries.append(summary)
        saved_csvs.append(csv_path)

    total_wall_sec = time.perf_counter() - overall_start
    report_text = build_report(
        summaries, n_battles, max_concurrent_battles, total_wall_sec
    )

    summary_path = output_path / SUMMARY_FILENAME
    summary_path.write_text(report_text + "\n", encoding="utf-8")

    print("\n" + report_text)
    print("\nSaved files:")
    for csv_path in saved_csvs:
        print(f"  - {csv_path}")
    print(f"  - {summary_path}")


def main():
    """Validate CLI arguments and launch the baseline round-robin."""
    args = parse_args()
    if args.battles <= 0:
        raise ValueError("--battles must be a positive integer.")
    if args.max_concurrent <= 0:
        raise ValueError("--max-concurrent must be a positive integer.")

    asyncio.run(
        run_all_baselines(
            n_battles=args.battles,
            output_dir=args.output_dir,
            max_concurrent_battles=args.max_concurrent,
        )
    )


if __name__ == "__main__":
    main()
