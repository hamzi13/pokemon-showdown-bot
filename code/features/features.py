"""Extract numeric state features from a poke-env Battle object.

Takes one poke-env Battle object (from replay playback or a live bot) and
returns a plain dictionary of numeric features describing the current turn.
Missing or unrevealed values safely fall back to 0 without crashing.
"""

from poke_env.battle import SideCondition, Status

FEATURE_NAMES = [
    "turn",
    "my_hp",
    "opp_hp",
    "my_alive",
    "opp_alive",
    "my_status",
    "opp_status",
    "my_boosts",
    "opp_boosts",
    "off_mult",
    "def_mult",
    "faster",
    "my_tera_used",
    "opp_tera_used",
    "opp_active_tera",
    "my_rocks",
    "opp_rocks",
    "my_spikes",
    "opp_spikes",
    "my_tspikes",
    "opp_tspikes",
    "my_web",
    "opp_web",
    "weather",
    "n_moves",
    "n_switches",
    "opp_revealed_moves",
]


def count_alive_pokemon(team_dict):
    """Count non-fainted Pokemon in a team dictionary."""
    if not team_dict:
        return 0
    alive_count = 0
    for pokemon in team_dict.values():
        if not pokemon.fainted:
            alive_count += 1
    return alive_count


def count_opponent_alive(battle):
    """Count alive opponent Pokemon out of 6, treating unseen ones as alive."""
    fainted_count = 0
    if battle.opponent_team:
        for pokemon in battle.opponent_team.values():
            if pokemon.fainted:
                fainted_count += 1
    alive_count = 6 - fainted_count
    if alive_count < 0:
        return 0
    return alive_count


def has_status_condition(pokemon):
    """Return 1 if the Pokemon has a non-faint status condition, else 0."""
    if pokemon is None:
        return 0
    if pokemon.status is None or pokemon.status == Status.FNT:
        return 0
    return 1


def sum_stat_boosts(pokemon):
    """Return the sum of all stat stage boosts on a Pokemon."""
    if pokemon is None or not pokemon.boosts:
        return 0
    total_boosts = 0
    for stage in pokemon.boosts.values():
        total_boosts += stage
    return total_boosts


def best_type_multiplier(attacker, defender):
    """Return the highest type effectiveness of attacker's types vs defender."""
    if attacker is None or defender is None:
        return 0
    if not attacker.types or defender.type_1 is None:
        return 0

    best_multiplier = 0
    found_valid_type = False
    for attack_type in attacker.types:
        if attack_type is None:
            continue
        multiplier = defender.damage_multiplier(attack_type)
        if not found_valid_type or multiplier > best_multiplier:
            best_multiplier = multiplier
            found_valid_type = True
    return best_multiplier


def compare_base_speed(my_active, opponent_active):
    """Return 1 if my base Speed is higher, 0.5 if tied, else 0."""
    if my_active is None or opponent_active is None:
        return 0
    my_stats = my_active.base_stats
    opponent_stats = opponent_active.base_stats
    if not my_stats or not opponent_stats:
        return 0
    if "spe" not in my_stats or "spe" not in opponent_stats:
        return 0

    my_speed = my_stats["spe"]
    opponent_speed = opponent_stats["spe"]
    if my_speed > opponent_speed:
        return 1
    if my_speed == opponent_speed:
        return 0.5
    return 0


def features(battle):
    """Return a plain dict of numeric features read from a poke-env Battle."""
    # Return all zeros if no Battle object was provided.
    if battle is None:
        empty_result = {}
        for name in FEATURE_NAMES:
            empty_result[name] = 0
        return empty_result

    # Read turn number and active Pokemon on both sides.
    turn = battle.turn if battle.turn is not None else 0
    my_active = battle.active_pokemon
    opponent_active = battle.opponent_active_pokemon

    # Read current HP fractions for both active Pokemon.
    if my_active is not None and my_active.current_hp_fraction is not None:
        my_hp = my_active.current_hp_fraction
    else:
        my_hp = 0

    if opponent_active is not None and opponent_active.current_hp_fraction is not None:
        opp_hp = opponent_active.current_hp_fraction
    else:
        opp_hp = 0

    # Read active status flags, stat stage sums, type matchups, and speed comparison.
    my_status = has_status_condition(my_active)
    opp_status = has_status_condition(opponent_active)
    my_boosts = sum_stat_boosts(my_active)
    opp_boosts = sum_stat_boosts(opponent_active)
    off_mult = best_type_multiplier(my_active, opponent_active)
    def_mult = best_type_multiplier(opponent_active, my_active)
    faster = compare_base_speed(my_active, opponent_active)

    # Read Terastallization flags for both teams and the opponent's active Pokemon.
    my_tera_used = 1 if battle.used_tera else 0
    opp_tera_used = 1 if battle.opponent_used_tera else 0
    if opponent_active is not None and opponent_active.is_terastallized:
        opp_active_tera = 1
    else:
        opp_active_tera = 0

    # Read entry hazards on both sides of the field (spikes count layers).
    my_side = battle.side_conditions if battle.side_conditions else {}
    opp_side = battle.opponent_side_conditions if battle.opponent_side_conditions else {}
    my_rocks = 1 if SideCondition.STEALTH_ROCK in my_side else 0
    opp_rocks = 1 if SideCondition.STEALTH_ROCK in opp_side else 0
    my_spikes = my_side.get(SideCondition.SPIKES, 0)
    opp_spikes = opp_side.get(SideCondition.SPIKES, 0)
    my_tspikes = my_side.get(SideCondition.TOXIC_SPIKES, 0)
    opp_tspikes = opp_side.get(SideCondition.TOXIC_SPIKES, 0)
    my_web = 1 if SideCondition.STICKY_WEB in my_side else 0
    opp_web = 1 if SideCondition.STICKY_WEB in opp_side else 0

    # Read active weather, legal actions available now, and revealed opponent moves.
    weather = 1 if battle.weather else 0
    n_moves = len(battle.available_moves) if battle.available_moves else 0
    n_switches = len(battle.available_switches) if battle.available_switches else 0
    if opponent_active is not None and opponent_active.moves:
        opp_revealed_moves = len(opponent_active.moves)
    else:
        opp_revealed_moves = 0

    return {
        "turn": turn,
        "my_hp": my_hp,
        "opp_hp": opp_hp,
        "my_alive": count_alive_pokemon(battle.team),
        "opp_alive": count_opponent_alive(battle),
        "my_status": my_status,
        "opp_status": opp_status,
        "my_boosts": my_boosts,
        "opp_boosts": opp_boosts,
        "off_mult": off_mult,
        "def_mult": def_mult,
        "faster": faster,
        "my_tera_used": my_tera_used,
        "opp_tera_used": opp_tera_used,
        "opp_active_tera": opp_active_tera,
        "my_rocks": my_rocks,
        "opp_rocks": opp_rocks,
        "my_spikes": my_spikes,
        "opp_spikes": opp_spikes,
        "my_tspikes": my_tspikes,
        "opp_tspikes": opp_tspikes,
        "my_web": my_web,
        "opp_web": opp_web,
        "weather": weather,
        "n_moves": n_moves,
        "n_switches": n_switches,
        "opp_revealed_moves": opp_revealed_moves,
    }
