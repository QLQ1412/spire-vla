"""Paired evaluation of greedy, single-frame policies on held-out Unlock levels."""
import argparse
import json
from collections import Counter
from itertools import count
from pathlib import Path

import torch
from PIL import Image
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor

from .common import ACTION_NAMES, action_from_text, make_env, policy_prompt


def key_nearby(env, color):
    x, y = env.agent_pos
    for dx, dy in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        obj = env.grid.get(x + dx, y + dy)
        if obj and obj.type == "key" and obj.color == color:
            return True
    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed-start", type=int, default=20000)
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--strict-only", action="store_true", help="Count only levels requiring a key")
    parser.add_argument("--history-size", type=int, default=0)
    parser.add_argument("--view-size", type=int, default=None)
    parser.add_argument("--tile-size", type=int, default=8)
    parser.add_argument("--global-view", action="store_true")
    args = parser.parse_args()
    path = "models/Qwen3.5-2B"
    proc = AutoProcessor.from_pretrained(path)
    model = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.bfloat16, device_map={"": 0})
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    cache = {}
    records = []
    for seed in count(args.seed_start):
        if len(records) >= args.episodes:
            break
        env = make_env(view_size=args.view_size, tile_size=args.tile_size, global_view=args.global_view)
        obs, _ = env.reset(seed=seed)
        world = env.unwrapped
        color = world.instrs.desc.color
        matching_doors = [obj for obj in world.grid.grid if obj and obj.type == "door" and obj.color == color]
        locked_matching_doors = [obj for obj in matching_doors if obj.is_locked]
        requires_key = bool(matching_doors) and len(locked_matching_doors) == len(matching_doors)
        if args.strict_only and not requires_key:
            env.close()
            continue
        near = key_nearby(world, color)
        picked = success = False
        counts = Counter()
        reason = "timeout"
        history = []
        reached_locked_door_with_key = False
        for _ in range(world.max_steps):
            recent = tuple(history[-args.history_size:]) if args.history_size else None
            key = (obs["mission"], obs["image"].tobytes(), recent)
            if key not in cache:
                msg = [{"role":"user","content":[{"type":"image","image":Image.fromarray(obs["image"])},{"type":"text","text":policy_prompt(obs["mission"], recent)}]}]
                inputs = proc.apply_chat_template(msg, tokenize=True, add_generation_prompt=True, enable_thinking=False, return_dict=True, return_tensors="pt").to(model.device)
                with torch.inference_mode():
                    ids = model.generate(**inputs, max_new_tokens=5, do_sample=False)
                answer = proc.decode(ids[0,inputs.input_ids.shape[1]:], skip_special_tokens=True)
                cache[key] = action_from_text(answer) if answer.strip() else None
            action = cache[key]
            if action is None:
                reason = "invalid"
                break
            counts[ACTION_NAMES[action]] += 1
            history.append(ACTION_NAMES[action])
            front = world.grid.get(*world.front_pos)
            reached_locked_door_with_key |= bool(
                front in locked_matching_doors and front.is_locked and world.carrying
                and world.carrying.type == 'key' and world.carrying.color == color)
            obs, reward, term, trunc, _ = env.step(action)
            near |= key_nearby(world, color)
            picked |= bool(world.carrying and world.carrying.type == "key" and world.carrying.color == color)
            if term or trunc:
                success = bool(term and reward > 0)
                reason = "success" if success else ("timeout" if trunc else "failure")
                break
        env.close()
        records.append(dict(seed=seed, requires_key=requires_key,
                            matching_doors=len(matching_doors),
                            locked_matching_doors=len(locked_matching_doors),
                            near_key=near, picked_key=picked, success=success,
                            reached_locked_door_with_key=reached_locked_door_with_key,
                            unlocked_target=any(not door.is_locked for door in locked_matching_doors),
                            strict_unlock_success=bool(success and requires_key and picked),
                            reason=reason, actions=dict(counts), steps=sum(counts.values())))
        args.output.write_text(json.dumps(records, indent=2), encoding="utf-8")
        print(seed, reason, flush=True)


if __name__ == "__main__":
    main()
