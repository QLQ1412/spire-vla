"""Pair SpireNet decisions with preceding rendered frames and visible controls."""
import base64
import bisect
import json
import sys
from pathlib import Path
from sts2_paths import GAME_DIR

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "sts2-validation"
MOD = (GAME_DIR / 'mods/AlphaDefectAdvisor')
sys.path.insert(0, str(MOD / "spirenet"))
from spire.proto import parse_frame
from spire.schema import G, CreatureCol, ActionCol, CardCol, MapNodeCol, Table, Verb
from spire.vocab import Vocab


def main():
    session = DATA/sys.argv[1] if len(sys.argv)>1 else max(DATA.glob("teacher-6*"))
    if session.parent!=DATA or not session.name.startswith("teacher-6"):
        raise ValueError("invalid session")
    frames = [line.split(",") for line in (session / "frames.csv").read_text().splitlines()]
    times = [(int(row[1]) - 621355968000000000) * 100 for row in frames]
    vocab = Vocab.load(MOD / "spirenet" / "vocab.json")
    synced = any(session.glob("*.decision"))
    if synced:
        decisions = [json.loads((session/(row[0]+".decision")).read_bytes()) for row in frames]
    else:
        decisions = [x for x in map(json.loads,(DATA / "teacher-policy.jsonl").read_bytes().splitlines())
                     if times[0]<=x["time_ns"]<=times[-1]]
    accepted = []
    rejected = []
    for number, decision in enumerate(decisions):
        index = number if synced else bisect.bisect_right(times,decision["time_ns"])-1
        frame_id = frames[index][0]
        age = (decision["time_ns"] - times[index]) / 1e9
        if synced and (str(decision["time_ns"])!=frame_id or not -1.2<=age<=0):
            rejected.append([number,"late capture"])
            continue
        if not synced and age>0.7:
            rejected.append([number,"stale image"])
            continue
        lines = (session / f"{frame_id}.state").read_text().splitlines()
        controls = {parts[0]: [int(parts[1]), int(parts[2])]
                    for line in lines[1:] if len(parts := line.split()) == 3}
        source = parse_frame(base64.b64decode(decision["frame"]))
        row = source.actions[decision["top_index"]]
        verb = Verb(int(row[ActionCol.VERB])).name
        state=lines[0].split()
        if int(state[1])!=source.gvals[G.TOTAL_FLOOR] or (verb in ("PLAY_CARD","END_TURN") and int(state[5])!=source.gvals[G.COMBAT_ROUND]):
            rejected.append([number,"floor or turn mismatch"])
            continue
        start = end = None
        label = None
        if verb == "PLAY_CARD":
            card = source.table(Table.CARDS)[int(row[ActionCol.SRC_ROW])]
            card_name = vocab.name("card", int(card[CardCol.CARD_ID]))
            hand_index = int(card[CardCol.POS])
            start = f"hand:{hand_index}:{card_name}"
            target = int(row[ActionCol.TGT_ROW])
            end = "playzone" if target < 0 else next((key for key in controls if key.startswith(f"enemy:{target}:")), None)
            if target>=0:
                foe=source.table(Table.CREATURES)[target]
                monster=vocab.name("monster",int(foe[CreatureCol.MODEL_ID]))
                suffix=f":{monster}:{foe[CreatureCol.HP]}"
                matches=[k for k in controls if k.startswith("enemy:") and k.endswith(suffix)]
                end=matches[0] if len(matches)==1 else None
            label = {"card": card_name, "hand_index": hand_index, "enemy_row": target}
        elif verb == "END_TURN":
            start = next((key for key in controls if key.startswith("NEndTurnButton:")), None)
            end = start
            label = {}
        elif verb == "TRAVEL":
            node = source.table(Table.MAP_NODES)[int(row[ActionCol.SRC_ROW])]
            start = f"map:{int(node[MapNodeCol.COL])},{int(node[MapNodeCol.ROW])}"
            end = start
            label = {"coord": start[4:]}
        else:
            rejected.append([number, "action type awaits mapping: " + verb])
            continue
        if start not in controls or end not in controls:
            rejected.append([number, "control absent", verb, start, end])
            continue
        before = (session / f"{frame_id}.state").read_bytes()
        changed = any((session / f"{frames[j][0]}.state").read_bytes() != before
                      for j in range(index + 1, min(index + 8, len(frames))))
        if not synced and not changed:
            rejected.append([number, "no subsequent state change", verb])
            continue
        origin = accepted[-1]["end"] if accepted and accepted[-1]["decision"]==number-1 else (960,540)
        points = []
        for k in range(9):
            u = k / 8
            points.append([round((origin[0] * (1-u) + controls[start][0] * u) / 1920, 6),
                           round((origin[1] * (1-u) + controls[start][1] * u) / 1080, 6), 0])
        for k in range(9):
            u = k / 8
            points.append([round((controls[start][0] * (1-u) + controls[end][0] * u) / 1920, 6),
                           round((controls[start][1] * (1-u) + controls[end][1] * u) / 1080, 6), 1])
        points.append([controls[end][0] / 1920, controls[end][1] / 1080, 0])
        accepted.append({"decision": number, "seed": (session/"started").read_text().strip(),
                         "label_source": "teacher_top_prediction", "execution_verified": False,
                         "capture_mode": "request" if synced else "periodic", "image": str(session / f"{frame_id}.png"),
                         "state": str(session / f"{frame_id}.state"), "age_s": round(age, 3),
                         "verb": verb, "label": label, "start": controls[start], "end": controls[end],
                         "top_index": decision["top_index"],
                         "confidence": max(decision["probabilities"]), "mouse_xy_pressed": points,
                         "mouse_source": "synthetic_from_visible_controls",
                         "source": "SpireNet-v2.2-real-game"})
    output = session / "candidates.jsonl"
    output.write_text("".join(json.dumps(x) + "\n" for x in accepted))
    report = {"session": session.name, "frames": len(frames), "decisions": len(decisions),
              "accepted": len(accepted), "rejected": len(rejected), "reasons": rejected[:12]}
    (session / "candidate-audit.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
