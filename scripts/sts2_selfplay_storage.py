"""Bounded retention for self-play artifacts. Never touches an active game batch."""
import argparse
import json
import shutil
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
PILOTS = (BASE / 'data/sts2-validation/flow-pilot').resolve()
RUNS = (BASE / 'outputs/sts2-selfplay').resolve()


def batch_dir(name):
    raw = PILOTS / name
    folder = raw.resolve()
    if raw.is_symlink() or folder.parent != PILOTS or not folder.name.startswith('batch-'):
        raise ValueError(f'Unsafe batch path: {folder}')
    return folder


def size(path):
    return sum(p.stat().st_size for p in path.rglob('*') if p.is_file()) if path.exists() else 0


def remove_failed_video(folder, seed, apply=False):
    folder = batch_dir(folder.name)
    d = folder / seed
    if not (folder / 'done').exists() or not (d / 'ended').exists():
        return 0
    if (d / 'ended').read_text().strip() == 'act1_complete':
        return 0
    raw = d / 'video'
    video = raw.resolve()
    if raw.is_symlink() or video.parent != d.resolve() or video.name != 'video':
        raise ValueError(f'Unsafe video path: {video}')
    n = size(video)
    if apply and video.is_dir():
        shutil.rmtree(video)
    return n


def remove_success_video(folder, seed, exported, apply=False):
    folder = batch_dir(folder.name)
    d = folder / seed
    raw = d / 'video'
    video = raw.resolve()
    if (not exported.is_file() or exported.stat().st_size < 1_000_000 or
        not (folder / 'done').exists() or not (d / 'ended').exists() or
        (d / 'ended').read_text().strip() != 'act1_complete' or
        raw.is_symlink() or video.parent != d.resolve() or video.name != 'video'):
        return 0
    n = size(video)
    if apply and video.is_dir():
        shutil.rmtree(video)
    return n


def prune_owned_runs(current, keep_failed=6, keep_success=2, apply=False):
    """Keep recent failures globally and the current run's last three plus best."""
    journals = []
    for p in RUNS.glob('*/journal.json'):
        try:
            value = json.loads(p.read_text(encoding='utf-8'))
            if value.get('schema') == 1 and value.get('seed') and value.get('games'):
                journals.append(value)
        except (ValueError, OSError):
            continue
    protected = set()
    all_failed = []
    all_success = []
    exported = set()
    for state in journals:
        games = state['games']
        if (state['run_dir'] == current['run_dir'] or
            state.get('pending_fit') or state.get('active')):
            protected.update(g['batch'] for g in games[-3:])
            if games:
                best = max(games, key=lambda g: g.get('floor', 0))
                protected.add(best['batch'])
        if state.get('pending_fit'):
            protected.add(Path(state['pending_fit']).name)
        if state.get('bootstrap'):
            protected.add(state['bootstrap']['batch'])
        if state.get('active'):
            # The active batch is not known until the game claims the arm.
            protected.update(p.name for p in PILOTS.glob('batch-*')
                             if p.name not in state['active'].get('before', []))
        for game in games:
            if 'floor' not in game:
                protected.add(game['batch'])
            if game.get('success'):
                all_success.append((game['batch'], state['seed']))
            else:
                all_failed.append((game['batch'], state['seed']))
        if state.get('video') and games and games[-1].get('success'):
            exported.add(games[-1]['batch'])
    recent = {name for name, _ in sorted(all_failed, key=lambda item: item[0])[-keep_failed:]}
    protected.update(recent)
    removed = []
    for name, seed in all_failed:
        if name in protected:
            continue
        folder = batch_dir(name)
        if not folder.is_dir() or not (folder / 'done').exists() or not (folder / seed / 'ended').exists():
            continue
        n = size(folder)
        if apply:
            shutil.rmtree(folder)
        removed.append(dict(batch=name, bytes=n))
    recent_success = {name for name, _ in sorted(all_success, key=lambda item: item[0])[-keep_success:]}
    for name, seed in all_success:
        if name in recent_success or name in protected or name not in exported:
            continue
        folder = batch_dir(name)
        d = folder / seed
        if not folder.is_dir() or not (folder / 'done').exists() or not (d / 'ended').exists():
            continue
        if (d / 'ended').read_text().strip() != 'act1_complete':
            continue
        n = size(folder)
        if apply:
            shutil.rmtree(folder)
        removed.append(dict(batch=name, bytes=n, exported_video_kept=True))
    return removed


def prune_legacy_videos(apply=False):
    removed = []
    for folder in PILOTS.glob('batch-*'):
        for ended in folder.glob('*/ended'):
            n = remove_failed_video(folder, ended.parent.name, apply)
            if n:
                removed.append(dict(batch=folder.name, seed=ended.parent.name, bytes=n))
    return removed


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true', help='Delete completed failed raw video directories')
    args = parser.parse_args()
    rows = prune_legacy_videos(args.apply)
    print(json.dumps(dict(applied=args.apply, directories=len(rows),
                          bytes=sum(r['bytes'] for r in rows), batches=rows), indent=2))
