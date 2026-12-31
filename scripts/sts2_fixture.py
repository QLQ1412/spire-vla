"""Prepare an isolated floor-2 fixture for the CR72U7LADUH4 experiment."""
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1] / "data/sts2-validation"
save = root / "before-cold-reload.save"
raw = save.read_bytes()
state = json.loads(raw)
rooms = state["acts"][0]["rooms"]
if not (state["rng"]["seed"] == "CR72U7LADUH4" and state["game_mode"] == "custom"
        and state["visited_map_coords"] == [{"col": 3, "row": 0}, {"col": 2, "row": 1}]
        and rooms["normal_encounters_visited"] == 0
        and rooms["normal_encounter_ids"][0] == "ENCOUNTER.TOADPOLES_WEAK"):
    raise ValueError("Not the expected test checkpoint")
rooms["normal_encounter_ids"][0] = "ENCOUNTER.SLUDGE_SPINNER_WEAK"
fixture = root / "isolated-first-fight.save"
fixture.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf8")
print("Verified fixture:", json.loads(fixture.read_bytes()) == state)
