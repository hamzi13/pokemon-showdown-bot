r"""Phase 2.2: a bot that prints everything it can see every turn, then plays randomly.

Purpose: find out exactly what a live bot knows (and what is hidden) about both
sides, because the replay parser and the feature function may only use that.

Run (server running, venv active, from code/):
    python bots\state_dump.py        -> 1 battle
    python bots\state_dump.py 3      -> 3 battles
Output goes to the screen AND to experiments\logs\state_dump.txt
"""
import asyncio
import sys
from pathlib import Path

from poke_env.player import Player, RandomPlayer

N_BATTLES = int(sys.argv[1]) if len(sys.argv) > 1 else 1
LOG = Path(__file__).resolve().parent.parent / "experiments" / "logs" / "state_dump.txt"
LOG.parent.mkdir(parents=True, exist_ok=True)
log_file = LOG.open("w", encoding="utf-8")


def out(*parts):
    """Print to the screen and to the log file."""
    line = " ".join(str(p) for p in parts)
    print(line)
    log_file.write(line + "\n")


def mon(p):
    """One line describing a Pokemon (works for ours and the opponent's)."""
    if p is None:
        return "None"
    types = "/".join(t.name for t in p.types if t is not None)
    boosts = {k: v for k, v in p.boosts.items() if v != 0}   # only non-zero boosts
    status = p.status.name if p.status else "-"
    tera = p.tera_type.name if p.tera_type else None
    return (f"{p.species} [{types}] L{p.level} HP {p.current_hp}/{p.max_hp} "
            f"({p.current_hp_fraction:.0%}) status={status} boosts={boosts} "
            f"item={p.item!r} ability={p.ability!r} tera={tera} "
            f"terastallized={p.is_terastallized} fainted={p.fainted}")


def move_line(m):
    return (f"{m.id} ({m.type.name}, {m.category.name}, power {m.base_power}, "
            f"acc {m.accuracy}, priority {m.priority}, PP {m.current_pp}/{m.max_pp})")


class StateDumpPlayer(Player):
    def choose_move(self, battle):
        out(f"\n===== {battle.battle_tag}  TURN {battle.turn} =====")

        # Our side: everything about our active Pokemon is known
        out("ME :", mon(battle.active_pokemon))
        if battle.active_pokemon is not None:
            out("     known moves:", list(battle.active_pokemon.moves))

        # Opponent side: only what has been revealed
        opp = battle.opponent_active_pokemon
        out("OPP:", mon(opp))
        if opp is not None:
            out("     revealed moves:", list(opp.moves))
            out("     possible abilities:", opp.possible_abilities)

        # What we are allowed to do right now
        out("AVAILABLE MOVES:")
        for m in battle.available_moves:
            out("   ", move_line(m))
        out("AVAILABLE SWITCHES:")
        for p in battle.available_switches:
            out("   ", p.species, f"{p.current_hp_fraction:.0%}")
        out("can_tera:", battle.can_tera)
        out("force_switch:", battle.force_switch)

        # The field
        out("weather:", dict(battle.weather))
        out("fields:", dict(battle.fields))
        out("our side conditions:", dict(battle.side_conditions))
        out("opp side conditions:", dict(battle.opponent_side_conditions))

        # Whole teams as poke-env knows them
        out(f"OUR TEAM ({len(battle.team)}):")
        for p in battle.team.values():
            out("   ", mon(p))
        out(f"OPP TEAM AS WE KNOW IT ({len(battle.opponent_team)} of 6 seen):")
        for p in battle.opponent_team.values():
            out("   ", mon(p))

        return self.choose_random_move(battle)


async def main():
    bot = StateDumpPlayer(battle_format="gen9randombattle")
    opponent = RandomPlayer(battle_format="gen9randombattle")
    try:
        await bot.battle_against(opponent, n_battles=N_BATTLES)
    finally:
        await bot.ps_client.stop_listening()
        await opponent.ps_client.stop_listening()
        out(f"\nDone: {bot.n_finished_battles} battle(s), won {bot.n_won_battles}.")
        log_file.close()
        print(f"Full log saved to {LOG}")


if __name__ == "__main__":
    asyncio.run(main())
