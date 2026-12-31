"""Collect mixed gameplay, adapt on action sequences, then train and score Unlock."""
import json
from pathlib import Path
import subprocess
import sys

from .common import ENV_ID, load_rows


DATA = Path('data/cpt-sft-v1')
OUTPUT = Path('outputs/cpt-sft-v1')
SCENES = ('BabyAI-GoToLocal-v0', 'BabyAI-Open-v0', 'BabyAI-Pickup-v0', 'BabyAI-UnlockLocal-v0')
CHECKPOINT_FILES = ('adapter_model.safetensors', 'optimizer.pt', 'scheduler.pt', 'rng_state.pth', 'trainer_state.json')


def run(module, *args):
    argv = [sys.executable, '-u', '-m', f'game_vla.{module}', *map(str, args)]
    print(subprocess.list2cmdline(argv), flush=True)
    subprocess.run(argv, check=True)


def collect(root, env, count, seed_start, strict=False):
    args = ['--out', root, '--env', env, '--episodes', count,
            '--seed-start', seed_start, '--seed-limit', seed_start + 9000]
    run('collect_supervised', *args, *(['--strict-unlock'] if strict else []))
    episodes = load_rows(root / 'episodes.jsonl')
    rows = load_rows(root / 'steps.jsonl')
    by_seed = {}
    for row in rows:
        steps = by_seed.setdefault(row['seed'], [])
        if row['step'] != len(steps) or not (root / row['image']).is_file():
            raise ValueError(f'Incomplete or duplicate trajectory in {root}: {row}')
        steps.append(row)
    if len(episodes) != count or {e['seed'] for e in episodes} != by_seed.keys():
        raise ValueError(f'Inconsistent trajectory manifests: {root}')
    for episode in episodes:
        if episode['steps'] != len(by_seed[episode['seed']]):
            raise ValueError(f'Inconsistent trajectory length: {episode}')
        if strict and not all(episode[key] for key in ('all_matching_doors_locked', 'picked_matching_key', 'unlocked_matching_door')):
            raise ValueError(f'Not a strict unlock demonstration: {episode}')
    print(f'{env}: {len(episodes)} episodes, {len(rows)} actions in {root}', flush=True)
    return rows


def mixed_split(split, count, offset):
    root = DATA / split
    root.mkdir(parents=True, exist_ok=True)
    staging = root / 'steps.jsonl.tmp'
    with staging.open('w', encoding='utf-8') as stream:
        for idx, env in enumerate(SCENES):
            source = root / env
            for row in collect(source, env, count, offset + idx * 10000):
                row['image'] = (source / row['image']).resolve().as_posix()
                stream.write(json.dumps(row) + '\n')
    staging.replace(root / 'steps.jsonl')
    return root


def train(stage, train_data, val_data, epochs, lr, *extra):
    output = OUTPUT / stage
    if (output / 'memory.json').is_file() and (output / 'adapter_model.safetensors').is_file():
        print(f'{stage} already finished', flush=True)
        return output
    checkpoints = [p for p in output.glob('checkpoint-*')
                   if all((p / name).is_file() for name in CHECKPOINT_FILES)]
    resume = []
    if checkpoints:
        latest = max(checkpoints, key=lambda p: int(p.name.split('-')[-1]))
        resume = ['--resume-from-checkpoint', latest]
    run('train', '--data', train_data, '--validation', val_data, '--output', output,
        '--epochs', epochs, '--learning-rate', lr, '--batch-size', 4,
        '--gradient-accumulation-steps', 4, '--save-every-steps', 250, '--history-size', 4,
        *extra, *resume)
    return output


def main():
    cpt_data = mixed_split('cpt-train', 120, 30000)
    cpt_val = mixed_split('cpt-validation', 20, 70000)
    cpt = train('cpt', cpt_data, cpt_val, 1, 1e-4, '--cpt-chunk-size', 4, '--repeat-gamma', 1)
    sft_data, sft_val = DATA / 'sft-train', DATA / 'sft-validation'
    collect(sft_data, ENV_ID, 500, 110000, strict=True)
    collect(sft_val, ENV_ID, 100, 120000, strict=True)
    sft = train('sft', sft_data, sft_val, 2, 5e-5, '--init-adapter', cpt)
    for adapter, history_size, name in [
        (Path('outputs/round3/adapter/checkpoint-11408'), 0, 'baseline-strict.json'),
        (sft, 4, 'cpt-sft-strict.json'),
    ]:
        report = OUTPUT / name
        if report.is_file() and len(json.loads(report.read_text(encoding='utf-8'))) == 100:
            continue
        run('round_eval', '--adapter', adapter, '--history-size', history_size,
            '--output', report, '--strict-only', '--episodes', 100, '--seed-start', 130000)


if __name__ == '__main__':
    main()
