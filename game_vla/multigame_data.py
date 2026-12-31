"""Build a mixed CPT corpus with recorded actions from procedural RGB games."""
from collections import Counter, deque
import json
from pathlib import Path
import random
from zlib import crc32

from PIL import Image, ImageDraw

from .common import load_rows


SIZE = 7
DIRECTIONS = {'left': (-1, 0), 'right': (1, 0), 'up': (0, -1), 'down': (0, 1)}
SCENES = ('maze', 'crate_puzzle', 'platform_jump')
MISSIONS = {
    'maze': 'Navigate around the walls and reach the green tile.',
    'crate_puzzle': 'Push the orange crate onto the green tile.',
    'platform_jump': 'Jump over the gaps and reach the green tile.',
}
ROOT = Path('data/multigame-cpt-v1')


def move(point, delta):
    return point[0] + delta[0], point[1] + delta[1]


class Level:
    def __init__(self, game, rng):
        self.game = game
        if game == 'platform_jump':
            start, finish = rng.choice((0, 1)), rng.choice((5, 6))
            gaps = set(rng.sample(range(start + 1, finish), rng.randint(1, 3)))
            self.walls = {(x, 6) for x in range(SIZE) if x not in gaps}
            self.walls.update(rng.sample([(x, y) for x in range(1, 6) for y in (2, 3, 4)], 2))
            self.start = (start, 5, 0)
            self.goal = (finish, 5)
            self.actions = ('left', 'right', 'jump', 'wait')
            return
        self.actions = tuple(DIRECTIONS)
        cells = [(x, y) for x in range(SIZE) for y in range(SIZE)]
        start, crate, self.goal, *walls = rng.sample(cells, 3 + (11 if game == 'maze' else 6))
        self.walls = set(walls)
        self.start = (start, crate if game == 'crate_puzzle' else None)

    def step(self, state, action):
        if self.game == 'platform_jump':
            x, y, velocity = state
            x = min(SIZE - 1, max(0, x + {'left': -1, 'right': 1}.get(action, 0)))
            if (x, y) in self.walls:
                return state
            grounded = (x, y + 1) in self.walls
            if action == 'jump' and grounded:
                velocity = -2
            elif grounded and velocity >= 0:
                velocity = 0
            if velocity < 0:
                for _ in range(-velocity):
                    if y == 0 or (x, y - 1) in self.walls:
                        velocity = 0
                        break
                    y -= 1
            elif not grounded:
                y += 1
            return (x, y, min(1, velocity + 1)) if y < SIZE else None

        player, crate = state
        delta = DIRECTIONS[action]
        dest = move(player, delta)
        if not self.free(dest):
            return state
        if dest == crate:
            crate = move(crate, delta)
            if not self.free(crate):
                return state
        return dest, crate

    def free(self, point):
        return all(0 <= coordinate < SIZE for coordinate in point) and point not in self.walls

    def won(self, state):
        if state is None:
            return False
        if self.game == 'platform_jump':
            return state[:2] == self.goal
        player, crate = state
        return (crate if crate is not None else player) == self.goal

    def plan(self, state):
        queue = deque([(state, None, 0)])
        visited = {state}
        while queue:
            current, first, distance = queue.popleft()
            if self.won(current):
                return first, distance
            for action in self.actions:
                nxt = self.step(current, action)
                if nxt is not None and nxt not in visited:
                    visited.add(nxt)
                    queue.append((nxt, first or action, distance + 1))
        return None, 0

    def image(self, state):
        platform = self.game == 'platform_jump'
        image = Image.new('RGB', (56, 56), '#163047' if platform else '#202630')
        draw = ImageDraw.Draw(image)

        def tile(point, color, inset=0):
            x, y = (i * 8 for i in point)
            draw.rectangle((x + inset, y + inset, x + 7 - inset, y + 7 - inset), fill=color)

        for wall in self.walls:
            tile(wall, '#976641' if platform else '#74818f')
        tile(self.goal, '#51d079', 1)
        if platform:
            player = state[:2]
        else:
            player, crate = state
            if crate is not None:
                tile(crate, '#f39849', 1)
        tile(player, '#55b8ff', 2)
        return image


def trajectory(game, seed, validation):
    rng = random.Random(seed)
    for _ in range(100):
        level = Level(game, rng)
        layout = repr((game, level.start, level.goal, sorted(level.walls))).encode()
        if (crc32(layout) % 5 == 0) != validation:
            continue
        _, distance = level.plan(level.start)
        if distance >= 3:
            break
    else:
        raise RuntimeError(f'Could not generate solvable {game} level for {seed}')

    state = level.start
    explore = seed % 10 == 0
    rows = []
    for _ in range(8 if explore else min(55, distance * 2 + 6)):
        action, _ = level.plan(state)
        if explore or rng.random() < 0.18:
            # Prefer meaningful state changes. Keep recoverable detours for noisy scripts.
            choices = []
            for candidate in level.actions:
                nxt = level.step(state, candidate)
                if nxt is not None and nxt != state and (explore or level.won(nxt) or level.plan(nxt)[0]):
                    choices.append(candidate)
            if choices:
                action = rng.choice(choices)
        if action is None:
            break
        rows.append((level.image(state), action))
        state = level.step(state, action)
        if state is None or level.won(state):
            break
    return rows, level.won(state), 'exploration' if explore else 'noisy_script'


def build_split(split, count, offset):
    root = ROOT / split
    images = root / 'images'
    images.mkdir(parents=True, exist_ok=True)
    stats = {game: Counter() for game in SCENES}
    old = Path('data/cpt-sft-v1') / split
    games_by_seed = {episode['seed']: folder.name for folder in old.iterdir() if folder.is_dir()
                     for episode in load_rows(folder / 'episodes.jsonl')}
    staging = root / 'steps.jsonl.tmp'
    with staging.open('w', encoding='utf-8') as stream:
        for row in load_rows(old / 'steps.jsonl'):
            row['game'] = games_by_seed[row['seed']]
            stats.setdefault(row['game'], Counter()).update(steps=1, episodes=int(row['step'] == 0))
            stream.write(json.dumps(row) + '\n')
        for index, game in enumerate(SCENES):
            seed_start = offset + index * 1000
            for seed in range(seed_start, seed_start + count):
                steps, success, source = trajectory(game, seed, split == 'cpt-validation')
                if not steps:
                    raise RuntimeError(f'Empty {game} trajectory at seed {seed}')
                stats[game].update(episodes=1, success=int(success), steps=len(steps))
                stats[game][source] += 1
                for step, (image, action) in enumerate(steps):
                    path = images / f'{seed}-{step}.png'
                    image.save(path)
                    row = dict(seed=seed, step=step, game=game, mission=MISSIONS[game],
                               image=path.relative_to(root).as_posix(), action=action,
                               source=source, episode_success=success)
                    stream.write(json.dumps(row) + '\n')
    staging.replace(root / 'steps.jsonl')
    report = json.dumps(stats, indent=2)
    (root / 'coverage.json').write_text(report, encoding='utf-8')
    print(f'{split}\n{report}', flush=True)


def main():
    build_split('cpt-train', 120, 200000)
    build_split('cpt-validation', 20, 210000)


if __name__ == '__main__':
    main()
