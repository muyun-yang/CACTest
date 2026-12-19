"""Portable 30-minute process monitor; resume only this explicitly launched run.

Use a persistent output volume. This does not provision or restart cloud nodes.
Create OUTPUT/STOP to disable recovery, or interrupt this process to stop it.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--interval', type=float, default=1800)
    parser.add_argument('--max-restarts', type=int, default=3)
    args = parser.parse_args()
    if args.interval <= 0 or args.max_restarts < 0:
        parser.error('invalid interval or restart limit')
    args.output.mkdir(parents=True, exist_ok=True)
    config = args.config.resolve()
    target = json.loads(config.read_text())['training']['steps']
    from rl_controller.runtime import load_checkpoint
    process = None
    try:
        for attempt in range(args.max_restarts + 1):
            if (args.output / 'STOP').exists():
                return
            previous = sorted(args.output.glob('attempt-*'))
            resume = next((p for p in reversed(previous) if (p / 'latest.pt').exists()), None)
            if resume and load_checkpoint(resume / 'latest.pt')['step'] >= target:
                return
            destination = args.output / f'attempt-{time.time_ns()}'
            command = [sys.executable, '-u', '-m', 'controller_mc_batched', 'train',
                       '--config', str(config), '--output', str(destination)]
            if resume:
                command += ['--resume', str(resume / 'latest.pt'), '--replay', str(resume / 'rollouts.jsonl')]
            with (args.output / f'worker-{attempt}-{time.time_ns()}.log').open('w') as log:
                process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
                while True:
                    try:
                        code = process.wait(timeout=args.interval)
                        break
                    except subprocess.TimeoutExpired:
                        status = {'checked_epoch': time.time(), 'pid': process.pid,
                                  'attempt': str(destination), 'status': 'running'}
                        print(json.dumps(status), flush=True)
                        (args.output / 'watch-status.json').write_text(json.dumps(status) + '\n')
                        if (args.output / 'STOP').exists():
                            process.terminate()
                            process.wait()
                            return
            if code == 0:
                return
            if (args.output / 'STOP').exists():
                return
            if not (destination / 'latest.pt').exists():
                raise RuntimeError('worker failed before a verified checkpoint; see worker log')
            print(json.dumps({'worker_exit': code, 'restart': attempt + 1}), flush=True)
        raise RuntimeError('recovery limit reached; inspect worker logs')
    finally:
        if process is not None and process.poll() is None:
            process.terminate()
            process.wait()


if __name__ == '__main__':
    main()
