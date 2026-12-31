"""Validate collected images/trajectories and report coverage across two splits."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from PIL import Image
from .common import ACTION_NAMES, load_rows


def audit(root):
    rows = load_rows(root / 'steps.jsonl')
    episodes = load_rows(root / 'episodes.jsonl')
    grouped = defaultdict(list)
    sizes = Counter()
    paths = set()
    for row in rows:
        assert row['action'] in ACTION_NAMES, row
        assert row['image'] not in paths, row['image']
        paths.add(row['image'])
        grouped[row['seed']].append(row)
        with Image.open(root / row['image']) as image:
            sizes[str(image.size)] += 1
            image.verify()
    assert len(episodes) == len(grouped)
    assert {e['seed'] for e in episodes} == set(grouped)
    for ep in episodes:
        trajectory = grouped[ep['seed']]
        assert [r['step'] for r in trajectory] == list(range(ep['steps']))
        assert all(r['mission'] == ep['mission'] for r in trajectory)
        assert dict(Counter(r['action'] for r in trajectory)) == ep['actions']
    assert len(list((root / 'images').glob('*.png'))) == len(rows)
    lengths = sorted(map(len, grouped.values()))
    return dict(path=str(root), episodes=len(episodes), samples=len(rows),
                seeds=sorted(grouped), image_sizes=dict(sizes),
                actions=dict(Counter(r['action'] for r in rows)),
                target_colors=dict(Counter(e['target_color'] for e in episodes)),
                episodes_with_action={a:sum(a in e['actions'] for e in episodes) for a in ACTION_NAMES},
                all_matching_doors_locked=sum(e['all_matching_doors_locked'] for e in episodes),
                picked_matching_key=sum(e['picked_matching_key'] for e in episodes),
                unlocked_matching_door=sum(e['unlocked_matching_door'] for e in episodes),
                trajectory_length=dict(min=min(lengths), median=lengths[len(lengths)//2], max=max(lengths)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train', type=Path, required=True)
    parser.add_argument('--validation', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    train, validation = audit(args.train), audit(args.validation)
    assert not set(train['seeds']) & set(validation['seeds']), 'Split seed overlap'
    assert not (set(train['seeds']) | set(validation['seeds'])) & set(range(20000,20030)), 'Evaluation seed overlap'
    report = dict(train=train, validation=validation, seed_overlap=False, image_verification='passed')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding='utf-8')
    for split in [train,validation]:
        print(json.dumps({k:v for k,v in split.items() if k!='seeds'}))


if __name__ == '__main__':
    main()
