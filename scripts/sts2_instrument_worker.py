"""Add local inference audit to the installed SpireNet worker, preserving a backup."""
from pathlib import Path
from sts2_paths import GAME_DIR

ROOT = Path(__file__).resolve().parents[1]
SOURCE = (GAME_DIR / 'mods/AlphaDefectAdvisor/worker.py')
BACKUP = ROOT / "references" / "worker-original.py"
OUTPUT = ROOT / "references" / "worker-instrumented.py"
original = SOURCE.read_text(encoding="utf8")
BACKUP.parent.mkdir(parents=True, exist_ok=True)
if not BACKUP.exists():
    BACKUP.write_text(original, encoding="utf8")
else:
    original = BACKUP.read_text(encoding="utf8")
needle = '        print(json.dumps(result, ensure_ascii=True, allow_nan=False), flush=True)'
assert original.count(needle) == 1
audit = r'''        if "p" in result and family == "spirenet":
            try:
                import time
                root = Path(__VALIDATION_DIR__)
                flag = root / "teacher.active"
                if flag.exists() and time.time()-flag.stat().st_mtime < 20:
                    name = flag.read_text().strip()
                    if name.startswith("teacher-") and name[8:].isdigit():
                        folder = root/name
                        stamp = time.time_ns()
                        pending = folder/(str(stamp)+".tmp")
                        pending.write_text(json.dumps(dict(time_ns=stamp, character=character,
                            frame=req["frame"],probabilities=result["p"],
                            top_index=max(range(len(result["p"])),key=result["p"].__getitem__))))
                        request = pending.with_suffix(".req")
                        pending.rename(request)
                        deadline = time.monotonic()+1.5
                        while request.exists() and time.monotonic()<deadline:
                            time.sleep(.01)
            except Exception as audit_error:
                print("Local audit failed: "+repr(audit_error),file=sys.stderr,flush=True)
'''
audit = audit.replace("__VALIDATION_DIR__", repr(str(ROOT / "data" / "sts2-validation")))
OUTPUT.write_text(original.replace(needle, audit + needle), encoding="utf8")
print(OUTPUT)
