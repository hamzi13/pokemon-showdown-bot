"""Extract numeric state features from a poke-env Battle object.

Takes one poke-env Battle object (from replay playback or a live bot) and
returns a plain dictionary of numeric features describing the current turn.
Uses only observer-visible information and falls back to 0 when data is missing.
"""

import math

from poke_env.battle import Move, MoveCategory, PokemonType, SideCondition, Status
from poke_env.data import to_id_str

STAT_NAMES = ["hp", "atk", "def", "spa", "spd", "spe"]

STANDARD_TYPES = [
    "bug",
    "dark",
    "dragon",
    "electric",
    "fairy",
    "fighting",
    "fire",
    "flying",
    "ghost",
    "grass",
    "ground",
    "ice",
    "normal",
    "poison",
    "psychic",
    "rock",
    "steel",
    "water",
]

# Base features plus the five newly added feature groups in a single shared list.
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
    "my_last_attack",
    "my_last_status",
    "my_last_switch",
    "opp_last_attack",
    "opp_last_status",
    "opp_last_switch",
    "my_turns_active",
    "opp_turns_active",
]

# Append base stat, speed, and active type column names in a consistent order.
for stat_name in STAT_NAMES:
    FEATURE_NAMES.append(f"my_base_{stat_name}")
for stat_name in STAT_NAMES:
    FEATURE_NAMES.append(f"opp_base_{stat_name}")

FEATURE_NAMES.append("my_speed")
FEATURE_NAMES.append("opp_speed_est")
FEATURE_NAMES.append("speed_ratio")

for type_name in STANDARD_TYPES:
    FEATURE_NAMES.append(f"my_type_{type_name}")
for type_name in STANDARD_TYPES:
    FEATURE_NAMES.append(f"opp_type_{type_name}")

# Cache Gen 9 move categories so repeated lookups across battles stay fast.
MOVE_CATEGORY_CACHE = {}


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


def get_move_category(move_name):
    """Look up a Gen 9 move category by display name and cache the result."""
    move_id = to_id_str(move_name)
    if move_id not in MOVE_CATEGORY_CACHE:
        try:
            MOVE_CATEGORY_CACHE[move_id] = Move(move_id, gen=9).category
        except ValueError:
            print(f"Warning: unknown move name in battle events: {move_name}")
            MOVE_CATEGORY_CACHE[move_id] = None
    return MOVE_CATEGORY_CACHE[move_id]


def group_events_by_turn(battle):
    """Group observed Showdown protocol events into a dict keyed by turn number."""
    # poke-env 0.17.0 does not expose battle.observations; it stores all parsed
    # observer-visible messages in battle._replay_data for both replays and live bots.
    replay_events = getattr(battle, "_replay_data", None)
    if not replay_events:
        return {}

    # Lead switches happen before |turn|1, so start collecting under turn 0.
    events_by_turn = {0: []}
    current_turn = 0
    for event in replay_events:
        if len(event) < 2:
            continue
        if event[1] == "turn" and len(event) >= 3:
            current_turn = int(event[2])
            if current_turn not in events_by_turn:
                events_by_turn[current_turn] = []
        else:
            events_by_turn[current_turn].append(event)
    return events_by_turn


def classify_side_action(turn_events, side_role):
    """Return 'attack', 'status', 'switch', or 'none' for one side in one turn."""
    if not side_role or not turn_events:
        return "none"

    # Scan the turn in order and stop at this side's first action or cant event.
    for event in turn_events:
        if len(event) < 3:
            continue
        event_kind = event[1]
        actor_ident = event[2]
        if not actor_ident.startswith(side_role):
            continue

        if event_kind == "cant":
            return "none"
        if event_kind == "switch":
            return "switch"
        if event_kind == "move":
            if len(event) < 4:
                return "attack"
            move_category = get_move_category(event[3])
            if move_category == MoveCategory.STATUS:
                return "status"
            return "attack"

    return "none"


def extract_last_actions(battle, events_by_turn):
    """Return 0/1 flags for each side's first action in the previous turn."""
    result = {
        "my_last_attack": 0,
        "my_last_status": 0,
        "my_last_switch": 0,
        "opp_last_attack": 0,
        "opp_last_status": 0,
        "opp_last_switch": 0,
    }

    # On turn 1 (or earlier), no previous turn has occurred yet.
    current_turn = battle.turn if battle.turn is not None else 0
    if current_turn <= 1:
        return result

    previous_events = events_by_turn.get(current_turn - 1, [])
    my_action = classify_side_action(previous_events, battle.player_role)
    opponent_action = classify_side_action(previous_events, battle.opponent_role)

    if my_action != "none":
        result[f"my_last_{my_action}"] = 1
    if opponent_action != "none":
        result[f"opp_last_{opponent_action}"] = 1
    return result


def find_last_switch_turn(events_by_turn, side_role):
    """Return the most recent turn when side_role switched a Pokemon in."""
    # Leads enter before turn 1, so default the last switch-in to turn 0.
    last_switch_turn = 0
    if not side_role or not events_by_turn:
        return last_switch_turn

    # Track both regular switches and forced phazing drags onto the field.
    for turn_number in sorted(events_by_turn.keys()):
        for event in events_by_turn[turn_number]:
            if len(event) < 3:
                continue
            if event[1] in ("switch", "drag") and event[2].startswith(side_role):
                last_switch_turn = turn_number
    return last_switch_turn


def extract_turns_active(battle, events_by_turn):
    """Return how many turns each side's active Pokemon has stayed on the field."""
    current_turn = battle.turn if battle.turn is not None else 0
    my_last_switch = find_last_switch_turn(events_by_turn, battle.player_role)
    opponent_last_switch = find_last_switch_turn(events_by_turn, battle.opponent_role)

    my_turns_active = current_turn - my_last_switch
    if my_turns_active < 0:
        my_turns_active = 0

    opp_turns_active = current_turn - opponent_last_switch
    if opp_turns_active < 0:
        opp_turns_active = 0

    return {
        "my_turns_active": my_turns_active,
        "opp_turns_active": opp_turns_active,
    }


def extract_base_stats(my_active, opponent_active):
    """Return the six Pokedex base stats for both active Pokemon."""
    result = {}

    # Read my active Pokemon's base stats, falling back to 0 if unavailable.
    if my_active is not None and my_active.base_stats:
        my_stats = my_active.base_stats
    else:
        my_stats = {}
    for stat_name in STAT_NAMES:
        result[f"my_base_{stat_name}"] = my_stats.get(stat_name, 0)

    # Read the opponent active Pokemon's base stats from its visible species.
    if opponent_active is not None and opponent_active.base_stats:
        opponent_stats = opponent_active.base_stats
    else:
        opponent_stats = {}
    for stat_name in STAT_NAMES:
        result[f"opp_base_{stat_name}"] = opponent_stats.get(stat_name, 0)

    return result


def extract_speed_features(my_active, opponent_active):
    """Return my real Speed stat, opponent estimated Speed, and their ratio."""
    # Use our own exact Speed stat from the battle request (no boosts applied).
    my_speed = 0
    if my_active is not None and my_active.stats:
        raw_speed = my_active.stats.get("spe")
        if raw_speed is not None:
            my_speed = raw_speed

    # Estimate opponent Speed using Random Battle defaults (31 IVs, 84 EVs, neutral).
    opp_speed_est = 0
    if opponent_active is not None and opponent_active.base_stats:
        base_speed = opponent_active.base_stats.get("spe", 0)
        level = opponent_active.level
        if base_speed and level:
            opp_speed_est = math.floor((2 * base_speed + 31 + 21) * level / 100) + 5

    # Compute the raw speed ratio while guarding against division by zero.
    if opp_speed_est > 0:
        speed_ratio = my_speed / opp_speed_est
    else:
        speed_ratio = 0.0

    return {
        "my_speed": my_speed,
        "opp_speed_est": opp_speed_est,
        "speed_ratio": speed_ratio,
    }


def get_current_type_names(pokemon):
    """Return lowercase names of a Pokemon's current types, handling Tera."""
    if pokemon is None:
        return []

    # When terastallized, use the Tera type unless it is Stellar (keeps base types).
    if pokemon.is_terastallized:
        if pokemon.tera_type is not None and pokemon.tera_type != PokemonType.STELLAR:
            active_types = [pokemon.tera_type]
        else:
            active_types = pokemon.base_types
    else:
        active_types = pokemon.types

    type_names = []
    for pokemon_type in active_types:
        if pokemon_type is not None:
            type_names.append(pokemon_type.name.lower())
    return type_names


def extract_active_types(my_active, opponent_active):
    """Return 0/1 columns for the 18 standard types of both active Pokemon."""
    result = {}

    # Set 1 for each current type of my active Pokemon and 0 for all others.
    my_type_names = get_current_type_names(my_active)
    for type_name in STANDARD_TYPES:
        if type_name in my_type_names:
            result[f"my_type_{type_name}"] = 1
        else:
            result[f"my_type_{type_name}"] = 0

    # Set 1 for each current type of the opponent's active Pokemon.
    opponent_type_names = get_current_type_names(opponent_active)
    for type_name in STANDARD_TYPES:
        if type_name in opponent_type_names:
            result[f"opp_type_{type_name}"] = 1
        else:
            result[f"opp_type_{type_name}"] = 0

    return result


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

    # Build the base feature dictionary first.
    result = {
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

    # Add previous-turn actions, turns active, base stats, speeds, and current types.
    events_by_turn = group_events_by_turn(battle)
    result.update(extract_last_actions(battle, events_by_turn))
    result.update(extract_turns_active(battle, events_by_turn))
    result.update(extract_base_stats(my_active, opponent_active))
    result.update(extract_speed_features(my_active, opponent_active))
    result.update(extract_active_types(my_active, opponent_active))

    return result
