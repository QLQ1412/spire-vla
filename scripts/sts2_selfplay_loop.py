"""Resumable first-act self-play -> offline correction -> checkpoint selection loop.

The live policy receives screenshots only. Game state is read after a run for
outcome verification and offline alignment, never to choose a live action.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from sts2_paths import STEAM_DIR
from sts2_selfplay_storage import remove_failed_video, remove_success_video, prune_owned_runs

BASE = Path(__file__).resolve().parents[1]
PILOTS = BASE / 'data/sts2-validation/flow-pilot'
OUT = BASE / 'outputs/sts2-selfplay'
DEFAULT_SEED = 'AAEE3592132'
PYTHON = BASE / '.venv-restored/Scripts/python.exe'
PILOT = BASE / 'scripts/sts2_flow_pilot.ps1'
FIT = BASE / 'scripts/sts2_online_fit.py'
FILM = BASE / 'scripts/sts2_film.py'
STEAM = (STEAM_DIR / 'steam.exe')


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    os.replace(tmp, path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(command, log):
    with log.open('a', encoding='utf-8') as stream:
        stream.write('\n$ ' + subprocess.list2cmdline([str(x) for x in command]) + '\n')
        stream.flush()
        proc = subprocess.Popen([str(x) for x in command], cwd=BASE,
                                stdout=stream, stderr=subprocess.STDOUT)
        return proc.wait()


def result(folder, seed):
    d = folder / seed
    ended = d / 'ended'
    if not ended.exists():
        raise RuntimeError(f'No natural game ending in {d}')
    outcome = ended.read_text().strip()
    terminal = (d / 'terminal.txt').read_text().strip() if (d / 'terminal.txt').exists() else ''
    actions = len(list(d.glob('*.ack')))
    complete = outcome == 'act1_complete' and 'floor=18' in terminal
    match = re.search(r'floor=(\d+)', terminal)
    states = sorted(d.glob('*.state'))
    floor = int(match.group(1)) if match else int(states[-1].read_text().split()[1]) if states else 0
    return dict(batch=folder.name, outcome=outcome, terminal=terminal,
                floor=floor, actions=actions, success=complete)


def choose_base(state):
    """Learn from the failure while retaining the deepest live checkpoint."""
    games = state['games']
    if len(games) < 2:
        return
    def floor(game):
        return game['floor'] if 'floor' in game else result(PILOTS / game['batch'], state['seed'])['floor']
    best = max(games, key=floor)
    current = games[-1]
    if floor(current) >= floor(best):
        return
    state['checkpoint'] = best['checkpoint']
    state['checkpoint_sha256'] = best['checkpoint_sha256']
    state.setdefault('rollbacks', []).append(dict(after=current['batch'],
                                                  to=best['batch'], floor=floor(best)))
    write(Path(state['run_dir']) / 'journal.json', state)
    print('rollback to best floor', floor(best), best['checkpoint'], flush=True)


def fit(state, folder):
    step = len(state['games'])
    target = Path(state['run_dir']) / f'fit-{step:02d}'
    target.mkdir(parents=True, exist_ok=True)
    if not (target / 'result.json').exists():
        replay = [PILOTS / g['batch'] for g in state['games'][-3:] if g['batch'] != folder.name]
        if state.get('bootstrap') and state['bootstrap']['batch'] != folder.name:
            replay.append(PILOTS / state['bootstrap']['batch'])
        command = [PYTHON, '-u', FIT, '--batch', folder, '--seed', state['seed'], '--start',
                   state['checkpoint'], '--out', target]
        for previous in replay:
            command += ['--replay-batch', previous]
        code = run(command, target / 'train.log')
        if code:
            raise RuntimeError(f'Training exited {code}; see {target / "train.log"}')
    report = json.loads((target / 'result.json').read_text(encoding='utf-8'))
    candidate = target / 'candidate.pt'
    selected = candidate.exists() and report['selected'] is not None
    if selected:
        state['checkpoint'] = str(candidate)
        state['checkpoint_sha256'] = digest(candidate)
    state['fits'].append(dict(batch=folder.name, report=str(target / 'result.json'),
                              selected=selected, checkpoint=state['checkpoint']))
    write(Path(state['run_dir']) / 'journal.json', state)
    print('fit', folder.name, 'aligned', report['aligned'], 'selected', selected, flush=True)
    return selected


def play(state):
    steam = None
    steam_list = subprocess.run(['tasklist.exe', '/FI', 'IMAGENAME eq steam.exe', '/NH'],
                                capture_output=True, text=True, check=False)
    steam_running = 'steam.exe' in steam_list.stdout.lower()
    if STEAM.is_file() and not steam_running:
        startup = subprocess.STARTUPINFO()
        startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        startup.wShowWindow = subprocess.SW_HIDE
        steam = subprocess.Popen([str(STEAM), '-silent'], cwd=STEAM.parent,
                                 startupinfo=startup, stdout=subprocess.DEVNULL,
                                 stderr=subprocess.DEVNULL)
        time.sleep(12)
    elif steam_running:
        time.sleep(4)
    game_no = state.get('counter',len(state['games'])) + 1
    log = Path(state['run_dir']) / f'game-{game_no:02d}.log'
    for attempt in range(3):
        before = {p.name for p in PILOTS.glob('batch-*')}
        state['active'] = dict(game=game_no, checkpoint=state['checkpoint'],
                               checkpoint_sha256=state['checkpoint_sha256'], log=str(log),
                               before=sorted(before))
        write(Path(state['run_dir']) / 'journal.json', state)
        print('play', game_no, state['checkpoint'], 'attempt', attempt + 1, flush=True)
        command = ['pwsh', '-NoProfile', '-NonInteractive', '-File', PILOT,
                   '-LocalTest', '-Model', 'night_loop', '-Extended',
                   '-Seeds', state['seed'], '-Weights', state['checkpoint']]
        code = run(command, log)
        new = [p for p in PILOTS.glob('batch-*') if p.name not in before]
        if code or len(new) != 1:
            if len(new) == 1 and (new[0] / 'error.log').exists():
                if state.get('schema') == 2:
                    raise RuntimeError(f'Pilot error in {new[0]}')
                d = new[0] / state['seed']
                if not (d / 'ended').exists():
                    (d / 'ended').write_text('stopped', encoding='ascii')
                (new[0] / 'done').write_text('stopped', encoding='ascii')
                return new[0]
            if not new and 'Game already running' in log.read_text(encoding='utf-8', errors='replace'):
                state['active'] = None
                write(Path(state['run_dir']) / 'journal.json', state)
                if attempt < 2:
                    print('waiting for previous game process to exit', flush=True)
                    time.sleep(20)
                    continue
            else:
                state['active'] = None if not new else state['active']
                write(Path(state['run_dir']) / 'journal.json', state)
            raise RuntimeError(f'Pilot exited {code}, new batches {len(new)}; see {log}')
        return new[0]
    raise RuntimeError(f'Game startup retries exhausted; see {log}')


def finish_game(state, folder):
    report = result(folder, state['seed'])
    state['games'].append(report | dict(checkpoint=state['checkpoint'],
                                        checkpoint_sha256=state['checkpoint_sha256']))
    state['active'] = None
    state['pending_fit'] = (str(folder) if not report['success'] and
                            report['outcome'] not in ('stopped',) else None)
    state['success'] = report['success']
    write(Path(state['run_dir']) / 'journal.json', state)
    print('result', json.dumps(report, ensure_ascii=False), flush=True)
    if not report['success']:
        try:
            freed = remove_failed_video(folder, state['seed'], apply=True)
            state['games'][-1]['pruned_video_bytes'] = freed
            write(Path(state['run_dir']) / 'journal.json', state)
            print('pruned failed video bytes', freed, flush=True)
        except OSError as error:
            state['storage_error'] = str(error)
            write(Path(state['run_dir']) / 'journal.json', state)
    return report


def recover_active(state):
    active = state.get('active')
    if not active:
        return
    before = set(active['before'])
    new = [p for p in PILOTS.glob('batch-*') if p.name not in before]
    if len(new) == 1 and (new[0] / 'done').exists():
        finish_game(state, new[0])
        return
    if len(new) == 1 and (new[0] / 'error.log').exists():
        d = new[0] / state['seed']
        if not (d / 'ended').exists():
            (d / 'ended').write_text('stopped', encoding='ascii')
        (new[0] / 'done').write_text('stopped', encoding='ascii')
        finish_game(state, new[0])
        return
    if not new and any(s in Path(active['log']).read_text(encoding='utf-8')
                       for s in ('Steam not running', 'Game closed before startup')):
        state['active'] = None
        write(Path(state['run_dir']) / 'journal.json', state)
        return
    raise RuntimeError('Previous game is unfinished. Inspect active log and game before resuming.')


def export_success(state):
    if state.get('video'):
        return
    batch = state['games'][-1]['batch']
    tag = f'act1-{state["seed"]}-selfplay-{batch}-4x'
    video = BASE / 'outputs/sts2-film' / (tag + '.mp4')
    code = run([PYTHON, '-u', FILM, PILOTS / batch / state['seed'],
                '--speed', '4', '--tag', tag], Path(state['run_dir']) / 'film.log')
    if code == 0 and video.is_file():
        state['video'] = str(video)
        state['pruned_success_video_bytes'] = remove_success_video(
            PILOTS / batch, state['seed'], video, apply=True)
        write(Path(state['run_dir']) / 'journal.json', state)
        print('video', video, flush=True)
    else:
        state['video_error'] = f'Film export exited {code}'
        write(Path(state['run_dir']) / 'journal.json', state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--seed', help='Use a seed with an audited expert demonstration')
    parser.add_argument('--start', type=Path, default=BASE / 'outputs/sts2-unified/pure-fit/reward.pt')
    parser.add_argument('--max-games', type=int, default=3)
    parser.add_argument('--bootstrap-batch', type=Path,
                        help='Process an existing failed self-play batch before the next live game')
    args = parser.parse_args()
    if args.max_games < 1:
        parser.error('--max-games must be positive')
    run_dir = (args.run_dir or OUT / ('run-' + datetime.now().strftime('%Y%m%d-%H%M%S'))).resolve()
    journal = run_dir / 'journal.json'
    if journal.exists():
        state = json.loads(journal.read_text(encoding='utf-8'))
        if args.seed and args.seed != state['seed']:
            parser.error('Seed differs from the existing run journal')
        recover_active(state)
    else:
        seed = args.seed or DEFAULT_SEED
        demonstrated = {json.loads(line)['seed'] for line in
                        (BASE / 'outputs/sts2-unified/expansion/train.jsonl').read_bytes().splitlines()}
        if seed not in demonstrated:
            parser.error(f'No expert demonstration for {seed}; choose one of {sorted(demonstrated)}')
        start = args.start.resolve()
        if not start.is_file():
            parser.error(f'Missing checkpoint: {start}')
        state = dict(schema=1, seed=seed, run_dir=str(run_dir), checkpoint=str(start),
                     checkpoint_sha256=digest(start), games=[], fits=[], active=None,
                     pending_fit=None, success=False, bootstrap=None)
        write(journal, state)
    if digest(Path(state['checkpoint'])) != state['checkpoint_sha256']:
        raise RuntimeError('Checkpoint changed')
    if args.bootstrap_batch and not state.get('bootstrap'):
        folder = args.bootstrap_batch.resolve()
        if not folder.is_dir() or not (folder / state['seed'] / 'ended').exists() or (folder / state['seed'] / 'ended').read_text().strip() != 'gameover':
            raise RuntimeError('Bootstrap requires a naturally failed batch on the training seed')
        state['bootstrap'] = result(folder, state['seed'])
        state['pending_fit'] = str(folder)
        write(journal, state)
    while len(state['games']) < args.max_games and not state['success']:
        if (run_dir / 'pause').exists():
            print('paused between games', flush=True)
            break
        if state['pending_fit']:
            folder = Path(state['pending_fit'])
            prior = next((f for f in state['fits'] if f['batch'] == folder.name), None)
            if prior is None:
                choose_base(state)
                updated = fit(state, folder)
            else:
                updated = prior['selected']
            if updated:
                state['no_update_retries'] = 0
            else:
                state['no_update_retries'] = state.get('no_update_retries', 0) + 1
                if state['no_update_retries'] > 2:
                    state['stopped_reason'] = 'Three failures without a validated weight update'
                    write(journal, state)
                    break
                print('No safe weight update; retrying the current checkpoint', flush=True)
            state['pending_fit'] = None
            state.pop('stopped_reason', None)
            write(journal, state)
            removed = prune_owned_runs(state, apply=True)
            if removed:
                state.setdefault('pruned_batches', []).extend(removed)
                write(journal, state)
                print('pruned old failed batches', len(removed), flush=True)
        folder = play(state)
        finish_game(state, folder)
    if state['success']:
        export_success(state)
        print('FIRST ACT COMPLETE', journal, flush=True)
    else:
        if len(state['games']) >= args.max_games:
            state['stopped_reason'] = 'game limit reached; resume with a higher --max-games'
            write(journal, state)
        print('stopped', state.get('stopped_reason', 'game limit or pause'), journal, flush=True)


if __name__ == '__main__':
    main()
