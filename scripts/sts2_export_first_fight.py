"""Export only a complete ReplayProbe run of the c619c8caef26f1f3 fixture."""
import json
import struct
import sys
from pathlib import Path


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()]


def export(run):
    source = "c619c8caef26f1f3"
    plays = {r["action"]["s"]: r for r in read(run.parent / (source + ".first-fight.jsonl"))}
    rows = read(run / "actions.jsonl")
    if (run / "error.txt").exists() or (run / "result.txt").read_text().strip() != "enemy=0 hp=69 round=3":
        raise ValueError("Incomplete or unexpected result")
    if [r["s"] for r in rows] != [27,29,31,34,49,52,54,56,59,62,79,81,83]:
        raise ValueError("Missing or reordered actions")
    output = []
    for r in rows:
        s = r["s"]
        path = run / f"{s}.png"
        with path.open("rb") as f:
            header = f.read(24)
        if not header.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError(path)
        size = struct.unpack(">II", header[16:])
        label = {"type": "end_turn"}
        if s in plays:
            a = plays[s]["action"]
            hand = plays[s]["before_hand"]
            idx = r["index"]
            if (not 0 <= idx < len(hand) or hand[idx] != [a["c"], a["id"]]
                    or r["turn"] != a["turn"] or r["hand"] != "".join(c[1][0] for c in hand)):
                raise ValueError(f"Replay mismatch at {s}")
            label = dict(type="play", index=idx, card=a["id"], target=a.get("target"))
        elif s not in (34,62) or r["index"] != -1:
            raise ValueError(s)
        output.append(json.dumps(dict(source=source, s=s, image=path.name, size=size,
                                     execution="engine", mouse=None, action=label)))
    (run / "semantic.jsonl").write_text("\n".join(output)+"\n", encoding="utf-8")
    print(run, len(output), "samples")


if __name__ == "__main__":
    export(Path(sys.argv[1]))
