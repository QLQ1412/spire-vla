"""Collect successful BabyAI expert episodes as RGB/action pairs."""
import argparse
import json
from collections import Counter
from pathlib import Path

from minigrid.utils.baby_ai_bot import BabyAIBot
from minigrid.envs.babyai.core.verifier import OpenInstr
from PIL import Image

from .common import ACTION_NAMES, ENV_ID, make_env


def collect(out, episodes, seed_start, env_id=ENV_ID, append=False, strict_unlock=False):
    root = Path(out)
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / "steps.jsonl"
    successes = 0
    steps_total = 0
    if manifest.exists() and not append:
        raise FileExistsError(f'Refusing to overwrite existing dataset: {manifest}')
    mode = 'a' if append else 'w'
    with manifest.open(mode, encoding="utf-8") as stream, (root / 'episodes.jsonl').open(mode, encoding='utf-8') as metadata:
        for seed in range(seed_start, seed_start + episodes):
            (root / 'current_seed.txt').write_text(str(seed))
            env = make_env(env_id)
            episode = []
            try:
                obs, _ = env.reset(seed=seed)
                world = env.unwrapped
                targets = list(world.instrs.desc.obj_set) if isinstance(world.instrs, OpenInstr) else []
                targets = [obj for obj in targets if obj.type == 'door']
                locked_targets = [obj for obj in targets if obj.is_locked]
                info = dict(seed=seed, env=env_id, mission=obs['mission'],
                            target_color=world.instrs.desc.color if targets else None,
                            matching_doors=len(targets), locked_matching_doors=len(locked_targets),
                            all_matching_doors_locked=bool(targets) and len(targets)==len(locked_targets),
                            picked_matching_key=False, unlocked_matching_door=False)
                if strict_unlock and not info['all_matching_doors_locked']:
                    continue
                bot = BabyAIBot(env.unwrapped)
                episode = []
                for step in range(env.unwrapped.max_steps):
                    action = int(bot.replan())
                    image_path = root / "images" / f"{seed:06d}_{step:04d}.png"
                    image_path.parent.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(obs["image"]).save(image_path)
                    episode.append({"image": image_path.relative_to(root).as_posix(), "mission": obs["mission"], "action": ACTION_NAMES[action], "seed": seed, "step": step})
                    obs, reward, terminated, truncated, _ = env.step(action)
                    info['picked_matching_key'] |= bool(world.carrying and world.carrying.type == 'key' and world.carrying.color == info['target_color'])
                    info['unlocked_matching_door'] |= any(not obj.is_locked for obj in locked_targets)
                    if terminated or truncated:
                        strict_success = info['picked_matching_key'] and info['unlocked_matching_door']
                        if terminated and reward > 0 and (not strict_unlock or strict_success):
                            for row in episode:
                                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                            successes += 1
                            steps_total += len(episode)
                            info.update(steps=len(episode), actions=dict(Counter(row['action'] for row in episode)))
                            metadata.write(json.dumps(info) + '\n')
                            metadata.flush()
                            stream.flush()
                            if successes % 25 == 0:
                                print(json.dumps(dict(successful=successes, steps=steps_total, seed=seed)), flush=True)
                        else:
                            for row in episode:
                                (root / row["image"]).unlink()
                        break
            except Exception:
                # A failed expert episode is excluded, and its partial images are removed.
                for row in episode:
                    (root / row["image"]).unlink(missing_ok=True)
                raise
            finally:
                env.close()
    print(json.dumps({"attempted": episodes, "successful": successes, "steps": steps_total, "manifest": str(manifest)}, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/train")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--env", default=ENV_ID)
    parser.add_argument('--append', action='store_true', help='Used by supervised collection to resume after a skipped seed')
    parser.add_argument('--strict-unlock', action='store_true')
    args = parser.parse_args()
    collect(args.out, args.episodes, args.seed_start, args.env, args.append, args.strict_unlock)


if __name__ == "__main__":
    main()
