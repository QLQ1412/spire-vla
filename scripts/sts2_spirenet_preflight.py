"""Check whether the released Ironclad SpireNet policy can run locally."""
import hashlib
import json
from pathlib import Path
from sts2_paths import GAME_DIR

ROOT = Path(__file__).resolve().parents[1]
SPIRE = ROOT / "references" / "spirenet"
MANIFEST = json.loads((SPIRE / "models" / "manifest.json").read_text())
MODEL = next(x for x in MANIFEST["models"] if x["character"] == "IRONCLAD")
WEIGHT = SPIRE / "checkpoints" / MODEL["file"]
GAME = (GAME_DIR / 'data_sts2_windows_x86_64/sts2.dll')


def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def main():
    report = {
        "source_present": (SPIRE / "README.md").is_file(),
        "weight_path": str(WEIGHT),
        "weight_present": WEIGHT.is_file(),
        "weight_verified": WEIGHT.is_file() and WEIGHT.stat().st_size == MODEL["bytes"] and digest(WEIGHT) == MODEL["sha256"],
        "game_path": str(GAME),
        "game_present": GAME.is_file(),
        "game_compatible_with_released_host": GAME.is_file() and digest(GAME) == MANIFEST["sts2_sha256"],
        "expected_game_version": MANIFEST["game_version"],
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["weight_verified"] and report["game_compatible_with_released_host"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
