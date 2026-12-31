"""Verify installed SpireNet advisor and run one local Ironclad inference."""
import base64
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from sts2_paths import GAME_DIR

GAME = GAME_DIR
MOD = GAME / "mods" / "AlphaDefectAdvisor"
MODEL = MOD / "spirenet" / "models" / "IRONCLAD-s49r4-h18-v97070-ema.pt"
EXPECTED = "c79ee4cafc1fa5939378eabb4855670184c4fb885fea640bbd6e367475a60222"


def main():
    if not MODEL.is_file():
        raise SystemExit("Installed Ironclad model is missing")
    sha = hashlib.file_digest(MODEL.open("rb"), "sha256").hexdigest()
    if sha != EXPECTED:
        raise SystemExit("Installed model SHA-256 mismatch")
    frame = base64.b64encode((MOD / "spirenet" / "probes" / "COMBAT.frame").read_bytes()).decode()
    requests = [
        {"op": "prepare", "family": "spirenet", "character": "IRONCLAD"},
        {"op": "infer", "family": "spirenet", "character": "IRONCLAD", "frame": frame, "measure": True},
    ]
    result = subprocess.run(
        [sys.executable, str(MOD / "worker.py")],
        input="".join(json.dumps(item) + "\n" for item in requests),
        text=True, capture_output=True, timeout=120, check=True,
    )
    answers = [json.loads(line) for line in result.stdout.splitlines()]
    if len(answers) != 2 or not answers[0].get("ready") or "p" not in answers[1]:
        raise SystemExit(result.stdout + result.stderr)
    print(json.dumps({"model_verified": True, "loaded": True,
                      "actions": len(answers[1]["p"]), "probability_sum": sum(answers[1]["p"]),
                      "inference_ms": answers[1].get("inferMs")}, indent=2))


if __name__ == "__main__":
    main()
