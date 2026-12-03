import gzip, json
from loader import iter_decisions
path = "data/processed/sim/gen9randombattle-2715818458.json.gz"

data = json.load(gzip.open(path))
p2_choice = {}

for x in data["players"]["p2"]["decisions"]:
    if x["forced"]:
        continue
    p2_choice[x["turn"]] = x["choice"]

for battle, d in iter_decisions(path, "p1"):
    if d["forced"]:
        continue

    print(d["turn"], 
          battle.active_pokemon.species, 
          battle.active_pokemon.current_hp_fraction, 
          battle.opponent_active_pokemon.current_hp_fraction,
          p2_choice.get(d["turn"]))