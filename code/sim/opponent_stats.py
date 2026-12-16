"""Estimate hidden opponent Pokemon stats using Gen 9 Random Battle defaults.

Takes a poke-env Pokemon or Battle object and computes all six battle stats
(hp, atk, def, spa, spd, spe) from base stats and level using IV 31, EV 84,
and a neutral nature, then fills battle.opponent_team without touching our team.
"""

import math

OTHER_STAT_NAMES = ["atk", "def", "spa", "spd", "spe"]


def estimate_stats(pokemon):
    """Estimate all six battle stats for one Pokemon from base stats and level."""
    # Read the visible base stats and level so we never rely on hidden opponent data.
    base_stats = pokemon.base_stats
    level = pokemon.level
    species_name = (pokemon.species or "").lower()

    # Compute HP with the Gen 9 Random Battle default rule (IV 31, EV 84 -> 21, neutral).
    # Shedinja is the only fixed species rule because its max HP is always 1.
    if species_name == "shedinja":
        estimated_hp = 1
    else:
        base_hp = base_stats["hp"]
        estimated_hp = math.floor((2 * base_hp + 31 + 21) * level / 100) + level + 10

    estimated = {"hp": estimated_hp}

    # Compute the five non-HP stats with the same IV 31, EV 84, neutral-nature formula.
    for stat_name in OTHER_STAT_NAMES:
        base_value = base_stats[stat_name]
        stat_value = math.floor((2 * base_value + 31 + 21) * level / 100) + 5
        estimated[stat_name] = stat_value

    return estimated


def fill_opponent_stats(battle):
    """Fill estimated stats on every Pokemon in battle.opponent_team."""
    # Stop early if the opponent has not revealed any Pokemon yet.
    if not battle.opponent_team:
        return

    # Recompute stats on every call because a Pokemon's forme can change mid-battle.
    # Only update battle.opponent_team so our own exact stats in battle.team stay untouched.
    for opponent_pokemon in battle.opponent_team.values():
        opponent_pokemon.stats = estimate_stats(opponent_pokemon)
