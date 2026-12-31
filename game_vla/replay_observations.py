"""Re-render strict Unlock demonstrations with the same seeds and actions."""
import argparse
from itertools import groupby
import json
from pathlib import Path

from PIL import Image

from .common import ACTION_NAMES, load_rows, make_env


def replay(source, output, view_size, tile_size, global_view=False):
    if source.resolve() == output.resolve() or (output / 'steps.jsonl').exists():
        raise ValueError('Choose a new output directory')
    episodes = {row['seed']: row for row in load_rows(source / 'episodes.jsonl')}
    rows = load_rows(source / 'steps.jsonl')
    (output / 'images').mkdir(parents=True, exist_ok=True)
    temp_manifest = output / 'steps.jsonl.tmp'
    completed = set()
    with temp_manifest.open('w', encoding='utf-8') as stream:
        for seed, group in groupby(rows, key=lambda row: row['seed']):
            trajectory = list(group)
            episode = episodes[seed]
            if seed in completed or len(trajectory) != episode['steps']:
                raise ValueError(f'Inconsistent source trajectory {seed}')
            env = make_env(view_size=view_size, tile_size=tile_size, global_view=global_view)
            try:
                obs, _ = env.reset(seed=seed)
                image_shape = obs['image'].shape
                world = env.unwrapped
                targets = list(world.instrs.desc.obj_set)
                color = world.instrs.desc.color
                if not targets or not all(obj.type == 'door' and obj.is_locked for obj in targets):
                    raise ValueError(f'Seed {seed} does not require a key')
                picked = False
                for index, row in enumerate(trajectory):
                    if obs['mission'] != row['mission'] or row['step'] != index:
                        raise ValueError(f'Source trajectory does not match replay at {seed}:{index}')
                    path = output / 'images' / f'{seed:06d}_{index:04d}.png'
                    Image.fromarray(obs['image']).save(path)
                    stream.write(json.dumps({**row, 'image': path.relative_to(output).as_posix()}) + '\n')
                    obs, reward, terminated, truncated, _ = env.step(ACTION_NAMES.index(row['action']))
                    carrying = world.carrying
                    picked |= bool(carrying and carrying.type == 'key' and carrying.color == color)
                    if terminated or truncated:
                        if index != len(trajectory) - 1 or reward <= 0 or not terminated:
                            raise ValueError(f'Replay ended unexpectedly for {seed} at step {index}')
                if not (terminated and reward > 0 and picked and any(not obj.is_locked for obj in targets)):
                    raise ValueError(f'Replay did not complete a strict unlock for {seed}')
            finally:
                env.close()
            completed.add(seed)
            if len(completed) % 50 == 0:
                print(f'{output}: {len(completed)}/{len(episodes)} trajectories', flush=True)
    if completed != episodes.keys():
        raise ValueError('Missing trajectories in source manifest')
    (output / 'episodes.jsonl').write_bytes((source / 'episodes.jsonl').read_bytes())
    report = dict(source=str(source), episodes=len(completed), steps=len(rows), view_size=view_size,
                  tile_size=tile_size, global_view=global_view,
                  image_width=image_shape[1], image_height=image_shape[0])
    (output / 'observation.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    temp_manifest.replace(output / 'steps.jsonl')
    print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--view-size', type=int, default=11)
    parser.add_argument('--tile-size', type=int, default=16)
    parser.add_argument('--global-view', action='store_true')
    args = parser.parse_args()
    if args.view_size < 3 or args.view_size % 2 == 0 or args.tile_size < 1:
        parser.error('View size must be odd and at least 3. Tile size must be positive.')
    replay(args.source, args.output, None if args.global_view else args.view_size, args.tile_size, args.global_view)


if __name__ == '__main__':
    main()
