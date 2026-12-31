"""Offline single-draw mouse evaluation on the locked Act 1 validation split.

Button scores >= 0.5 are down. A valid gesture starts and finishes released
with exactly one press. Event errors are conditional on valid gestures.
Joint hit rates count invalid gestures as misses. Distances are measured at
the original capture resolution, not the encoder input resolution. Hits are
geometric proxies, not evidence of successful gameplay.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import time
import sys

import numpy as np

from sts2_mouse_queue import DATA, atomic

OUT = DATA.parents[1] / "outputs/sts2-act1-epoch1"


def split(name):
    data = (OUT / f"act1-{name}.jsonl").read_bytes()
    if hashlib.sha256(data).hexdigest() != json.loads((OUT / "manifest.json").read_bytes())[name]:
        raise ValueError(f"Frozen {name} split changed")
    return list(map(json.loads, data.splitlines()))


def seeds(rows):
    folders = {(DATA / r["image"]).resolve().parent for r in rows}
    if not folders or any(f.parent != DATA.resolve() or not f.name.startswith("teacher-") for f in folders):
        raise ValueError("Expected images in teacher-* capture directories")
    values = {(folder / "started").read_text(encoding="utf-8-sig").strip().upper() for folder in folders}
    if any(not value.isalnum() for value in values):
        raise ValueError("Invalid capture seed")
    return values


def events(button):
    transitions = np.flatnonzero(np.diff(button)) + 1
    if not button[0] and len(transitions) == 2:
        return tuple(transitions)
    return None


def measure(target, prediction, size):
    y, x = np.asarray(target, dtype=float), np.asarray(prediction, dtype=float)
    if y.shape != (32, 4) or x.shape != y.shape or not np.isfinite([x, y]).all():
        raise ValueError("Expected finite 32 x 4 trajectories")
    actual, predicted = y[:, 2] >= .5, x[:, 2] >= .5
    truth, guess = events(actual), events(predicted)
    if truth is None:
        raise ValueError("Invalid reference gesture")
    tx, ty = x[:, 3].clip(min=0).cumsum(), y[:, 3].cumsum()
    xy = x[:, :2].clip(0, 1)
    m = dict(valid=guess is not None, button_accuracy=(actual == predicted).mean(),
             offscreen_fraction=(xy != x[:, :2]).any(axis=1).mean(),
             negative_dt_fraction=(x[:, 3] < 0).mean(),
             path_px=np.linalg.norm((xy - y[:, :2]) * size, axis=1).mean(),
             duration_ms=abs(tx[-1] - ty[-1]) * 1000,
             both_32px=False, both_64px=False)
    if guess is None:
        return m
    for label, i, j in zip(("down", "up"), truth, guess):
        m[label + "_px"] = np.linalg.norm((xy[j] - y[i, :2]) * size)
        m[label + "_ms"] = abs(tx[j] - ty[i]) * 1000
        m[label + "_steps"] = abs(j - i)
    m["hold_ms"] = abs((tx[guess[1]] - tx[guess[0]]) - (ty[truth[1]] - ty[truth[0]])) * 1000
    for radius in (32, 64):
        m[f"both_{radius}px"] = max(m["down_px"], m["up_px"]) <= radius
    return m


def summarize(rows):
    result = {"n": len(rows), "valid_n": sum(r["valid"] for r in rows)}
    for key in sorted(set().union(*rows)):
        values = [r[key] for r in rows if key in r]
        result[key] = round(float(np.mean(values)), 6)
        if key in ("down_px", "up_px"):
            result[key + "_p50"] = round(float(np.median(values)), 3)
            result[key + "_p90"] = round(float(np.percentile(values, 90)), 3)
    return result


def load_predictor(args, report):
    import torch
    from PIL import Image
    from peft import PeftModel
    import sts2_flow_train as tr

    state = torch.load(OUT / ("latest.pt" if args.latest else "flow.pt"),
                       weights_only=True, map_location="cpu")
    if state["cfg"] != tr.CFG:
        raise ValueError("Checkpoint and trainer configurations differ")
    report["checkpoint"] = state.get("seen", "final")
    proc = tr.AutoProcessor.from_pretrained(tr.MODEL, local_files_only=True)
    template = proc.apply_chat_template([dict(role="user", content=[dict(type="image")])],
                                        tokenize=False, add_generation_prompt=True)
    base = tr.AutoModelForImageTextToText.from_pretrained(
        tr.MODEL, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa").model
    flow = tr.Flow(base.config.text_config.hidden_size)
    if args.latest:
        model = tr.get_peft_model(base, tr.LoraConfig(
            r=tr.CFG["rank"], lora_alpha=16,
            target_modules=r".*language_model.*self_attn\.(q_proj|v_proj)"))
        tr.set_peft_model_state_dict(model, state["adapter"])
        flow.load_state_dict(state["flow"])
    else:
        model = PeftModel.from_pretrained(base, OUT / "adapter", local_files_only=True)
        flow.load_state_dict(state["model"])
    model.to(args.device).eval()
    flow.to(args.device).eval()

    @torch.inference_mode()
    def predict(path):
        with Image.open(path) as im:
            rgb = im.convert("RGB").resize((tr.CFG["width"], tr.CFG["height"]), Image.Resampling.LANCZOS)
        batch = proc(text=[template], images=[rgb], return_tensors="pt").to(args.device)
        # Stable per-example noise even if the size of the evaluation subset changes.
        key = f"{args.seed}/{path.parent.name}/{path.name}".encode()
        seed = args.seed if getattr(args,'fixed_noise',False) else int.from_bytes(hashlib.sha256(key).digest()[:8], "little")
        gen = torch.Generator().manual_seed(seed)
        x = torch.randn(1, tr.CFG["steps"], 4, generator=gen).to(args.device)
        features = model(**batch, use_cache=False).last_hidden_state
        for i in range(args.steps):
            t = x.new_full((1, 1, 1), i / args.steps)
            x = x + flow(x, t, features) / args.steps
        return (x[0] / x.new_tensor([2, 2, 2, 30]) + x.new_tensor([.5, .5, .5, .03])).cpu().numpy()

    return predict


def evaluate(args):
    train, val = split("train"), split("val")
    report = dict(seed=args.seed, train_n=len(train), validation_n=len(val),
                  manifest=json.loads((OUT / "manifest.json").read_bytes()))
    if args.test_manifest:
        data = args.test_manifest.read_bytes()
        test = list(map(json.loads, data.splitlines()))
        test_seeds = seeds(test)
        overlap = test_seeds & (seeds(train) | seeds(val))
        if overlap:
            raise ValueError(f"Test seeds overlap train or validation: {sorted(overlap)}")
        report.update(test_sha256=hashlib.sha256(data).hexdigest(), test_n=len(test),
                      test_seeds=sorted(test_seeds))
        val = test
    random.Random(args.seed).shuffle(val)
    val = val[:args.limit]
    mean = np.mean([row["action"] for row in train], axis=0)
    report.update(evaluated_n=len(val), split="test" if args.test_manifest else "validation")
    predictions = []
    predictors = {"train_mean": lambda _: mean}
    if not args.baseline_only:
        report["euler_steps"] = args.steps
        predictors["model"] = load_predictor(args, report)
    groups = {name: defaultdict(list) for name in predictors}
    start = time.monotonic()
    for index,row in enumerate(val,1):
        image = DATA / row["image"]
        size = list(map(int, image.with_suffix(".meta").read_text().split()[1:3]))
        controls = image.with_suffix(".cmd").read_text(encoding="utf8").split()[1:]
        if len(controls) not in (1, 2) or len(size) != 2 or min(size) < 1:
            raise ValueError(f"Bad capture metadata for {image}")
        kind = "drag" if len(controls) == 2 else "click"
        category = kind + "/" + "->".join(c.split(":")[0] for c in controls)
        for name, fn in predictors.items():
            action = fn(image)
            metrics = measure(row["action"], action, size)
            if name == "model" and args.predictions:
                predictions.append(json.dumps(dict(image=row["image"], action=action.tolist()), allow_nan=False))
            for group in ("all", kind, category):
                groups[name][group].append(metrics)
        if index==1 or index%32==0 or index==len(val):
            print(f"evaluated {index}/{len(val)} in {time.monotonic()-start:.1f}s",
                  file=sys.stderr,flush=True)
    for name, grouped in groups.items():
        report[name] = {g: summarize(rows) for g, rows in sorted(grouped.items())}
    if args.predictions:
        atomic(args.predictions, "\n".join(predictions) + "\n")
    return report


def self_test():
    y = np.zeros((32, 4))
    y[8:30, 2] = 1
    y[1:, 3] = .02
    size = [1920, 1080]
    perfect = measure(y, y, size)
    assert perfect["both_32px"] and perfect["down_px"] == perfect["up_ms"] == 0
    x = y.copy()
    x[8, 2] = 0
    x[9, 0], x[30, 1] = .025, .05
    shifted = measure(y, x, size)
    assert np.allclose([shifted[k] for k in ("down_px", "up_px", "down_ms", "hold_ms")], [48, 54, 20, 20])
    assert shifted["both_64px"] and not shifted["both_32px"]
    x[15, 2] = 0
    invalid = measure(y, x, size)
    result = summarize([invalid, perfect])
    assert result["valid_n"] == 1 and result["both_32px"] == .5 and "up_ms" not in invalid
    assert not measure(y, np.zeros_like(y), size)["valid"]
    print("Self-test passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--baseline-only", action="store_true")
    mode.add_argument("--latest", action="store_true", help="Read latest.pt instead of final adapter and flow.pt")
    mode.add_argument("--self-test", action="store_true")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--output", type=Path, help="Optional JSON report path")
    parser.add_argument("--test-manifest", type=Path, help="JSONL for held-out seeds outside train and validation")
    parser.add_argument("--predictions", type=Path, help="Model-only JSONL, raw normalized 32x4 action before clipping")
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    if args.steps < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Limit and steps must be positive")
    if args.predictions and args.baseline_only:
        parser.error("--predictions requires model inference")
    protected = {OUT / f"act1-{s}.jsonl" for s in ("train", "val")} | {OUT / "manifest.json"}
    if args.test_manifest:
        protected.add(args.test_manifest.resolve())
    for dest in (args.output, args.predictions):
        if dest:
            if dest.resolve() in protected:
                parser.error("Output paths must differ from input manifests and each other")
            protected.add(dest.resolve())
    report = json.dumps(evaluate(args), indent=2, allow_nan=False)
    if args.output:
        atomic(args.output, report)
    print(report)


if __name__ == "__main__":
    main()
