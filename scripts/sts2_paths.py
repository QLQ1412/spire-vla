"""Shared paths for local Steam deployments. No game access on import."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def local_path(name, default):
    setting = ROOT / ".local" / (name + ".txt")
    value = os.environ.get(name)
    if not value and setting.is_file():
        value = setting.read_text(encoding="utf-8-sig").strip()
    return Path(value or default)


STEAM_DIR = local_path("STEAM_DIR", Path(os.environ.get("ProgramFiles(x86)", "C:/Program Files (x86)")) / "Steam")
GAME_DIR = local_path("STS2_GAME_DIR", STEAM_DIR / "steamapps/common/Slay the Spire 2")
