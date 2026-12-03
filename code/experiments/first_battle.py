r"""Phase 1.4 install test: two random bots battle on our local Showdown server.

Run (server must be running, venv active):
    python experiments\first_battle.py        -> 1 battle
    python experiments\first_battle.py 100    -> 100 battles (speed test)
"""
import asyncio
import sys
import time

from poke_env.player import RandomPlayer

N_BATTLES = int(sys.argv[1]) if len(sys.argv) > 1 else 1


async def main():
    p1 = RandomPlayer(battle_format="gen9randombattle", max_concurrent_battles=1)
    p2 = RandomPlayer(battle_format="gen9randombattle", max_concurrent_battles=1)

    start = time.perf_counter()
    try:
        await p1.battle_against(p2, n_battles=N_BATTLES)
    finally:
        await p1.ps_client.stop_listening()
        await p2.ps_client.stop_listening()
    elapsed = time.perf_counter() - start

    print(f"Battles finished: {p1.n_finished_battles}")
    print(f"Player 1 won:     {p1.n_won_battles}")
    print(f"Time: {elapsed:.1f} s  ->  {p1.n_finished_battles / (elapsed / 60):.1f} battles per minute")


if __name__ == "__main__":
    asyncio.run(main())
