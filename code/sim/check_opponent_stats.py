"""Verify opponent stat estimates and smoke-test poke-env's damage calculator.

Loads 300 random ok battles (seed 42), compares estimated opponent stats from
p1's view against p2's true stats, and runs calculate_damage on the first 50
battles. Prints the report and writes the exact same text to sim/results_4a.txt.
"""

import logging
import random
import sys
import time
from pathlib import Path

# Add code/ to sys.path so sibling packages import cleanly when run from code/.
CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from poke_env.calc import calculate_damage

from data.loader import SIM_DIR, iter_decisions, load_ok_ids
from sim.opponent_stats import estimate_stats, fill_opponent_stats

STAT_NAMES = ["hp", "atk", "def", "spa", "spd", "spe"]
SAMPLE_BATTLES = 300
SMOKE_TEST_BATTLES = 50
RANDOM_SEED = 42
RESULTS_PATH = CODE_DIR / "sim" / "results_4a.txt"


def make_quiet_logger():
    """Return a silent logger so poke-env replay playback stays clean."""
    # Attach a NullHandler so poke-env warnings do not clutter the report output.
    quiet_logger = logging.getLogger("check_opponent_stats_quiet")
    quiet_logger.setLevel(logging.CRITICAL)
    quiet_logger.propagate = False
    if not quiet_logger.handlers:
        quiet_logger.addHandler(logging.NullHandler())
    return quiet_logger


def get_last_battle_state(sim_path, side, quiet_logger):
    """Replay one side of a battle to its final decision and return that Battle."""
    # Iterate through every decision so the returned Battle holds all seen Pokemon.
    last_battle = None
    for battle, decision in iter_decisions(sim_path, side, logger=quiet_logger):
        last_battle = battle
    return last_battle


def mismatch_sort_key(entry):
    """Sort key that ranks mismatches by largest absolute stat error first."""
    # Break ties deterministically by species and stat name so output is repeatable.
    return (entry["abs_diff"], entry["species"], entry["stat"])


def format_stats_row(stats_dict):
    """Format a six-stat dictionary on one compact line for easy side-by-side reading."""
    # Print stats in the standard hp/atk/def/spa/spd/spe order.
    parts = []
    for stat_name in STAT_NAMES:
        parts.append(f"{stat_name}={stats_dict[stat_name]}")
    return ", ".join(parts)


def run_stat_check(battle_ids, quiet_logger):
    """Compare p1's estimated opponent stats against p2's true stats across battles."""
    # Prepare per-stat counters and lists to hold mismatches and full sample Pokemon.
    compared_count = 0
    unmatched_count = 0
    exact_counts = {}
    diff_sums = {}
    max_diffs = {}
    for stat_name in STAT_NAMES:
        exact_counts[stat_name] = 0
        diff_sums[stat_name] = 0
        max_diffs[stat_name] = 0

    all_mismatches = []
    sample_pokemon = []

    # Replay each battle from both perspectives so we can pair estimated and true stats.
    total_battles = len(battle_ids)
    for index, battle_id in enumerate(battle_ids):
        if (index + 1) % 100 == 0:
            print(f"Stat check progress: {index + 1} / {total_battles} battles")

        sim_path = SIM_DIR / f"{battle_id}.json.gz"
        p1_battle = get_last_battle_state(sim_path, "p1", quiet_logger)
        p2_battle = get_last_battle_state(sim_path, "p2", quiet_logger)
        if p1_battle is None or p2_battle is None:
            continue

        # Index p2's true team by species name for straightforward matching.
        true_by_species = {}
        for true_pokemon in p2_battle.team.values():
            true_by_species[true_pokemon.species] = true_pokemon

        # Match every opponent Pokemon seen by p1 against p2's true Pokemon of the same species.
        for seen_pokemon in p1_battle.opponent_team.values():
            species_name = seen_pokemon.species
            if species_name not in true_by_species:
                unmatched_count += 1
                continue

            true_pokemon = true_by_species[species_name]
            estimated_stats = estimate_stats(seen_pokemon)
            true_stats = true_pokemon.stats
            compared_count += 1

            # Save the first three matched Pokemon to print their full stat tables later.
            if len(sample_pokemon) < 3:
                sample_pokemon.append(
                    {
                        "species": species_name,
                        "level": seen_pokemon.level,
                        "base_stats": dict(seen_pokemon.base_stats),
                        "estimated": dict(estimated_stats),
                        "true": dict(true_stats),
                    }
                )

            # Record exact matches, absolute differences, and any mismatch details per stat.
            true_moves = sorted(list(true_pokemon.moves.keys()))
            for stat_name in STAT_NAMES:
                estimated_value = estimated_stats[stat_name]
                true_value = true_stats[stat_name]
                abs_diff = abs(estimated_value - true_value)

                if abs_diff == 0:
                    exact_counts[stat_name] += 1
                else:
                    all_mismatches.append(
                        {
                            "species": species_name,
                            "level": seen_pokemon.level,
                            "stat": stat_name,
                            "estimated": estimated_value,
                            "true": true_value,
                            "abs_diff": abs_diff,
                            "moves": true_moves,
                        }
                    )

                diff_sums[stat_name] += abs_diff
                if abs_diff > max_diffs[stat_name]:
                    max_diffs[stat_name] = abs_diff

    # Order mismatches from largest error down so we can show the top 10.
    all_mismatches.sort(key=mismatch_sort_key, reverse=True)

    return {
        "compared_count": compared_count,
        "unmatched_count": unmatched_count,
        "exact_counts": exact_counts,
        "diff_sums": diff_sums,
        "max_diffs": max_diffs,
        "top_mismatches": all_mismatches[:10],
        "sample_pokemon": sample_pokemon,
    }


def run_damage_smoke_test(battle_ids, quiet_logger):
    """Run calculate_damage across decisions in the first 50 battles (p1 view)."""
    # Track total calls, successes, error counts, sample error messages, and damage examples.
    total_calls = 0
    ok_calls = 0
    error_counts = {}
    error_messages = {}
    example_lines = []

    # Walk p1's decisions and test every available move against the active opponent.
    for battle_id in battle_ids:
        sim_path = SIM_DIR / f"{battle_id}.json.gz"
        battle_has_example = False

        for battle, decision in iter_decisions(sim_path, "p1", logger=quiet_logger):
            our_active = battle.active_pokemon
            opponent_active = battle.opponent_active_pokemon
            if our_active is None or opponent_active is None:
                continue

            # Recompute opponent stats before calling calculate_damage on this turn.
            fill_opponent_stats(battle)

            # Build identifiers in poke-env's "<role>: <name>" format (matching team dict keys).
            attacker_id = our_active.identifier(battle.player_role)
            defender_id = opponent_active.identifier(battle.opponent_role)

            for move in battle.available_moves:
                total_calls += 1
                try:
                    min_damage, max_damage = calculate_damage(
                        attacker_id, defender_id, move, battle
                    )
                    ok_calls += 1
                except Exception as error:
                    # Count every failure by type and keep the first three messages per type.
                    error_type = type(error).__name__
                    if error_type not in error_counts:
                        error_counts[error_type] = 0
                        error_messages[error_type] = []
                    error_counts[error_type] += 1
                    if len(error_messages[error_type]) < 3:
                        detail = (
                            f"{battle_id} turn {battle.turn} "
                            f"{our_active.species} {move.id} -> {opponent_active.species}: "
                            f"{error}"
                        )
                        error_messages[error_type].append(detail)
                    continue

                # Save up to five varied damaging move examples (at most one per battle).
                if (
                    len(example_lines) < 5
                    and not battle_has_example
                    and max_damage > 0
                ):
                    estimated_max_hp = opponent_active.stats["hp"]
                    min_percent = round(100 * min_damage / estimated_max_hp)
                    max_percent = round(100 * max_damage / estimated_max_hp)
                    type_multiplier = float(opponent_active.damage_multiplier(move))
                    example_line = (
                        f"turn {battle.turn}: {our_active.name} {move.id} -> "
                        f"{opponent_active.name}: {min_damage} to {max_damage} HP = "
                        f"{min_percent}% to {max_percent}% of estimated max HP "
                        f"(type multiplier {type_multiplier})"
                    )
                    example_lines.append(example_line)
                    battle_has_example = True

    return {
        "total_calls": total_calls,
        "ok_calls": ok_calls,
        "error_counts": error_counts,
        "error_messages": error_messages,
        "example_lines": example_lines,
    }


def build_report(stat_results, smoke_results, elapsed_seconds):
    """Format the full stat-check and damage-smoke-test report as plain text."""
    lines = []

    # Section A: stat estimation accuracy against p2's true stats.
    compared_count = stat_results["compared_count"]
    unmatched_count = stat_results["unmatched_count"]
    lines.append("=== PART A: Opponent Stat Estimation Check (300 battles, seed 42) ===")
    lines.append(f"Pokemon compared: {compared_count}")
    lines.append(f"Pokemon unmatched (species not on other side): {unmatched_count}")
    lines.append("")
    lines.append("Per-stat accuracy:")
    lines.append(f"{'Stat':<6} {'Exact %':>10} {'Mean Abs Diff':>15} {'Max Diff':>10}")
    for stat_name in STAT_NAMES:
        if compared_count > 0:
            exact_pct = 100.0 * stat_results["exact_counts"][stat_name] / compared_count
            mean_diff = stat_results["diff_sums"][stat_name] / compared_count
        else:
            exact_pct = 0.0
            mean_diff = 0.0
        max_diff = stat_results["max_diffs"][stat_name]
        lines.append(
            f"{stat_name:<6} {exact_pct:>9.2f}% {mean_diff:>15.2f} {max_diff:>10}"
        )

    # Top 10 largest individual stat mismatches with the true Pokemon's full moveset.
    lines.append("")
    lines.append("Top 10 biggest mismatches:")
    for rank, item in enumerate(stat_results["top_mismatches"], start=1):
        move_text = ", ".join(item["moves"])
        lines.append(
            f"  {rank:>2}. {item['species']} (L{item['level']}) {item['stat']}: "
            f"est={item['estimated']} true={item['true']} "
            f"(diff={item['abs_diff']}) | true moves: [{move_text}]"
        )

    # Full base / estimated / true stat dump for three sample Pokemon.
    lines.append("")
    lines.append("3 sample Pokemon in full:")
    for sample_index, sample in enumerate(stat_results["sample_pokemon"], start=1):
        lines.append(f"  Sample {sample_index}: {sample['species']} (L{sample['level']})")
        lines.append(f"    base:      {format_stats_row(sample['base_stats'])}")
        lines.append(f"    estimated: {format_stats_row(sample['estimated'])}")
        lines.append(f"    true:      {format_stats_row(sample['true'])}")

    # Section B: calculate_damage smoke test summary and sample lines.
    lines.append("")
    lines.append("=== PART B: Damage Calculator Smoke Test (first 50 battles, p1 view) ===")
    lines.append(f"Total calculate_damage calls: {smoke_results['total_calls']}")
    lines.append(f"Calls OK:                     {smoke_results['ok_calls']}")

    if not smoke_results["error_counts"]:
        lines.append("Errors by type: none (0 errors)")
    else:
        lines.append("Errors by type:")
        for error_type in sorted(smoke_results["error_counts"].keys()):
            count = smoke_results["error_counts"][error_type]
            lines.append(f"  {error_type}: {count}")
            for message in smoke_results["error_messages"][error_type]:
                lines.append(f"    - {message}")

    lines.append("")
    lines.append("5 example damage calculations:")
    for example_line in smoke_results["example_lines"]:
        lines.append(f"  {example_line}")

    lines.append("")
    lines.append(f"Total run time: {elapsed_seconds:.2f} seconds")
    return "\n".join(lines) + "\n"


def main():
    """Run both checks on 300 seeded battles, print the report, and save it."""
    # Start the timer before loading ids and replaying battles.
    start_time = time.perf_counter()
    quiet_logger = make_quiet_logger()

    # Sample 300 ok battle IDs with a fixed seed so results are reproducible.
    ok_ids = load_ok_ids()
    rng = random.Random(RANDOM_SEED)
    selected_ids = rng.sample(ok_ids, min(SAMPLE_BATTLES, len(ok_ids)))

    # Run Part A on all 300 battles and Part B on the first 50 battles.
    stat_results = run_stat_check(selected_ids, quiet_logger)
    smoke_ids = selected_ids[:SMOKE_TEST_BATTLES]
    smoke_results = run_damage_smoke_test(smoke_ids, quiet_logger)

    elapsed_seconds = time.perf_counter() - start_time
    report_text = build_report(stat_results, smoke_results, elapsed_seconds)

    # Print the report to the terminal and save the exact same text to disk.
    print()
    print(report_text, end="")
    RESULTS_PATH.write_text(report_text, encoding="utf-8")


if __name__ == "__main__":
    main()
