"""Resume collection, skipping expert episodes that stall or fail."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from .common import ENV_ID, load_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--episodes', type=int, required=True)
    parser.add_argument('--seed-start', type=int, required=True)
    parser.add_argument('--seed-limit', type=int, required=True)
    parser.add_argument('--timeout', type=float, default=20)
    parser.add_argument('--env', default=ENV_ID)
    parser.add_argument('--strict-unlock', action='store_true')
    args = parser.parse_args()
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=True)
    next_seed = args.seed_start
    current = root / 'current_seed.txt'
    while True:
        metadata = root / 'episodes.jsonl'
        done = load_rows(metadata) if metadata.exists() else []
        if len(done) >= args.episodes:
            print(json.dumps(dict(successful=len(done), path=str(root))), flush=True)
            return
        next_seed = max(next_seed, max((r['seed'] for r in done), default=next_seed-1)+1)
        if next_seed >= args.seed_limit:
            raise RuntimeError('Seed budget exhausted')
        count = min(args.episodes-len(done), args.seed_limit-next_seed)
        command = [sys.executable,'-u','-m','game_vla.collect','--out',str(root),
                   '--episodes',str(count),'--seed-start',str(next_seed),'--append','--env',args.env]
        if args.strict_unlock:
            command.append('--strict-unlock')
        current.write_text(str(next_seed))
        with (root/'worker.log').open('a', encoding='utf-8') as log:
            proc = subprocess.Popen(command, stdout=log, stderr=log)
            last_seed, changed = None, time.monotonic()
            reason = 'failed'
            try:
                while proc.poll() is None:
                    try:
                        seed = int(current.read_text())
                    except (ValueError, FileNotFoundError):
                        seed = next_seed
                    if seed != last_seed:
                        last_seed, changed = seed, time.monotonic()
                    if time.monotonic()-changed > args.timeout:
                        reason = 'timeout'
                        proc.kill()
                        break
                    time.sleep(.25)
            finally:
                if proc.poll() is None:
                    proc.kill()
                proc.wait()
        done = load_rows(metadata)
        completed = {r['seed'] for r in done}
        if proc.returncode == 0:
            next_seed += count
        else:
            failed_seed = last_seed if last_seed is not None else next_seed
            try:
                failed_seed = int(current.read_text())
            except ValueError:
                pass
            if failed_seed not in completed:
                for image in (root/'images').glob(f'{failed_seed:06d}_*.png'):
                    image.unlink()
                with (root/'skipped.jsonl').open('a') as stream:
                    stream.write(json.dumps(dict(seed=failed_seed,reason=reason))+'\n')
            next_seed = failed_seed+1
        print(json.dumps(dict(successful=len(done),next_seed=next_seed)),flush=True)


if __name__ == '__main__':
    main()
