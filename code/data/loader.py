r"""Offline loader that rebuilds poke-env Battle objects from re-simulated games.

Replays each player's Showdown channel stream from `data/processed/sim/<id>.json.gz`
through the exact same message dispatch as `poke_env.player.player.Player._handle_battle_message`
so offline Battle state matches live play.

Run checks (from `code/`, venv active, no Showdown server needed):
    python data\loader.py
"""

from __future__ import annotations

import csv
import gzip
import logging
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union

import orjson

from poke_env.battle.battle import Battle
from poke_env.player.player import Player
from poke_env.teambuilder.teambuilder import Teambuilder

DATA_DIR = Path(__file__).resolve().parent
SIM_DIR = DATA_DIR / "processed" / "sim"
SIM_INDEX = DATA_DIR / "processed" / "sim_index.csv"

MESSAGES_TO_IGNORE = Player.MESSAGES_TO_IGNORE

_DEFAULT_LOGGER = logging.getLogger(__name__)


def load_ok_ids(index_path: Union[str, Path] = SIM_INDEX) -> List[str]:
    """Return replay ids marked ok=true in sim_index.csv."""
    ok_ids: List[str] = []
    with open(index_path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("ok", "").strip().lower() == "true":
                ok_ids.append(row["id"])
    return ok_ids


def _dispatch_line(
    battle: Battle,
    line: str,
    logger: logging.Logger,
    strict_battle_tracking: bool = False,
) -> None:
    """Mirror poke_env.player.player.Player._handle_battle_message for one line."""
    split_message = line.split("|")
    if not split_message:
        return
    elif len(split_message) == 1:
        # Live Player only checks OTS rejection during teampreview here.
        return
    elif split_message[1] == "":
        battle.parse_message(split_message)
    elif split_message[1] in MESSAGES_TO_IGNORE:
        pass
    elif split_message[1] == "request":
        if split_message[2]:
            request = orjson.loads(split_message[2])
            battle.parse_request(request, strict_battle_tracking)
    elif split_message[1] == "showteam":
        role = split_message[2]
        teambuilder_team = Teambuilder.parse_packed_team("|".join(split_message[3:]))
        teampreview_team = (
            battle.teampreview_team
            if role == battle.player_role
            else battle.teampreview_opponent_team
        )
        for preview_mon in teampreview_team:
            teambuilder_mon = [
                m
                for m in teambuilder_team
                if m.nickname is not None and preview_mon.identifies_as(m.nickname)
            ][0]
            mon = battle.get_pokemon(
                f"{role}: {teambuilder_mon.nickname}",
                details=preview_mon._last_details,
            )
            mon._update_from_teambuilder(teambuilder_mon)
    elif split_message[1] == "win" or split_message[1] == "tie":
        if split_message[1] == "win":
            battle.won_by(split_message[2])
        else:
            battle.tied()
    elif split_message[1] == "error":
        logger.log(25, "Error message received: %s", "|".join(split_message))
        if not (
            split_message[2].startswith("[Unavailable choice]")
            or split_message[2].startswith("[Invalid choice]")
        ):
            logger.critical("Unexpected error message: %s", split_message)
    elif split_message[1] == "bigerror":
        logger.warning("Received 'bigerror' message: %s", split_message)
    else:
        battle.parse_message(split_message)


def iter_decisions(
    sim_path: Union[str, Path],
    side: str,
    *,
    logger: Optional[logging.Logger] = None,
    strict_battle_tracking: bool = False,
) -> Iterator[Tuple[Battle, Dict[str, Any]]]:
    """Yield (battle, decision_dict) for one player at every decision point.

    Yields the live Battle object right after processing that decision's
    `|request|` line (do not assume earlier yielded references stay frozen).
    """
    if side not in ("p1", "p2"):
        raise ValueError(f"side must be 'p1' or 'p2', got {side!r}")

    log = logger if logger is not None else _DEFAULT_LOGGER

    with gzip.open(sim_path, "rb") as f:
        sim_data = orjson.loads(f.read())

    player_data = sim_data["players"][side]
    battle = Battle(
        battle_tag=sim_data["id"],
        username=player_data["name"],
        logger=log,
        gen=9,
        save_replays=False,
    )

    stream: List[str] = player_data["stream"]
    decisions: List[Dict[str, Any]] = player_data["decisions"]
    dec_idx = 0
    n_decisions = len(decisions)

    for i, line in enumerate(stream):
        _dispatch_line(battle, line, log, strict_battle_tracking=strict_battle_tracking)
        while dec_idx < n_decisions and decisions[dec_idx]["stream_index"] == i:
            yield battle, decisions[dec_idx]
            dec_idx += 1


class _LogCapture(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.INFO)
        self.counts: Counter[Tuple[str, str]] = Counter()

    def emit(self, record: logging.LogRecord) -> None:
        self.counts[(record.levelname, record.getMessage())] += 1


def _run_checks(n_sample: int = 200, seed: int = 42) -> None:
    check_logger = logging.getLogger("loader_check")
    check_logger.setLevel(logging.INFO)
    check_logger.propagate = False
    capture = _LogCapture()
    check_logger.addHandler(capture)

    # Check (a): gen9randombattle-2715818458, side p1, first decision
    sample_id = "gen9randombattle-2715818458"
    sample_path = SIM_DIR / f"{sample_id}.json.gz"
    battle, decision = next(iter_decisions(sample_path, "p1", logger=check_logger))
    active = battle.active_pokemon
    opp_active = battle.opponent_active_pokemon
    avail_move_ids = [m.id for m in battle.available_moves]
    avail_switch_species = [p.species for p in battle.available_switches]

    print(f"=== Check (a): {sample_id} (p1, first decision) ===")
    print(f"active_pokemon: {active.species if active else None} (HP: {active.current_hp if active else None}/{active.max_hp if active else None})")
    print(f"available_moves: {avail_move_ids}")
    print(f"available_switches: {avail_switch_species}")
    print(
        f"opponent_active_pokemon: {opp_active.species if opp_active else None} "
        f"(hp_fraction: {opp_active.current_hp_fraction if opp_active else None})"
    )
    print(f"battle.turn: {battle.turn}")
    print(f"decision choice: {decision['choice']!r}")
    assert "aurawheel" in avail_move_ids, f"'aurawheel' not in {avail_move_ids}"
    print("aurawheel in available_moves: OK\n")

    # Check (b) & (c): 200 random ok ids, both sides
    ok_ids = load_ok_ids()
    rng = random.Random(seed)
    chosen_ids = rng.sample(ok_ids, min(n_sample, len(ok_ids)))

    # Read expected decision counts from sim_index.csv so timing measures iter_decisions cleanly
    expected_counts: Dict[str, Tuple[int, int]] = {}
    chosen_set = set(chosen_ids)
    with open(SIM_INDEX, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            rid = row["id"]
            if rid in chosen_set:
                expected_counts[rid] = (int(row["n_dec_p1"]), int(row["n_dec_p2"]))

    total_sides = 0
    total_decisions = 0
    checked_move_decisions = 0
    count_mismatches = 0
    move_mismatches = 0
    mismatch_examples: List[str] = []

    t0 = time.perf_counter()
    for rid in chosen_ids:
        sim_path = SIM_DIR / f"{rid}.json.gz"
        exp_p1, exp_p2 = expected_counts[rid]
        for side, exp_n in (("p1", exp_p1), ("p2", exp_p2)):
            total_sides += 1
            yielded = 0
            for b, dec in iter_decisions(sim_path, side, logger=check_logger):
                yielded += 1
                total_decisions += 1
                choice = dec["choice"]
                if not dec["forced"] and choice.startswith("move "):
                    checked_move_decisions += 1
                    move_id = choice.split()[1]
                    avail_ids = [m.id for m in b.available_moves]
                    if move_id not in avail_ids:
                        move_mismatches += 1
                        if len(mismatch_examples) < 10:
                            mismatch_examples.append(
                                f"{rid} {side} turn={b.turn} choice={choice!r} "
                                f"avail={avail_ids} active={b.active_pokemon.species if b.active_pokemon else None}"
                            )
            if yielded != exp_n:
                count_mismatches += 1
                if len(mismatch_examples) < 10:
                    mismatch_examples.append(
                        f"{rid} {side} count mismatch: yielded={yielded} expected={exp_n}"
                    )
    elapsed = time.perf_counter() - t0

    print(f"=== Check (b): {len(chosen_ids)} random ok battles (both sides = {total_sides} streams) ===")
    print(f"total_decisions_yielded: {total_decisions}")
    print(f"decision_count_mismatches: {count_mismatches}")
    print(f"checked_unforced_move_decisions: {checked_move_decisions}")
    print(f"move_not_in_available_moves: {move_mismatches}")
    if mismatch_examples:
        print("mismatch examples (up to 10):")
        for ex in mismatch_examples:
            print(f"  - {ex}")
    print()

    print("=== Check (c): Timing ===")
    avg_per_battle_ms = (elapsed / len(chosen_ids)) * 1000.0
    avg_per_side_ms = (elapsed / total_sides) * 1000.0
    print(f"total_time: {elapsed:.3f}s for {len(chosen_ids)} battles ({total_sides} sides)")
    print(f"avg_time_per_battle: {avg_per_battle_ms:.2f} ms (both sides)")
    print(f"avg_time_per_side: {avg_per_side_ms:.2f} ms")
    print()

    print("=== poke-env log messages / warnings ===")
    if not capture.counts:
        print("(none)")
    else:
        for (level, msg), cnt in capture.counts.most_common():
            print(f"[{level}] x{cnt}: {msg}")


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    _run_checks(n_sample=n)
