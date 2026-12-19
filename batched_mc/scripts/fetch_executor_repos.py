"""Explicitly fetch the three pinned executor dependencies; never load models."""
import json
from pathlib import Path
import subprocess

root = Path(__file__).resolve().parents[1]
lock = json.loads((root / 'configs/executor-repositories.lock.json').read_text())
for entry in lock['repositories']:
    target = root / 'external' / entry['directory']
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(['git', 'clone', '--no-checkout', entry['url'], str(target)], check=True)
    if subprocess.check_output(['git', '-C', str(target), 'status', '--porcelain'], text=True).strip():
        # A newly cloned --no-checkout repository has an unpopulated index.
        head = subprocess.run(['git', '-C', str(target), 'rev-parse', '--verify', 'HEAD'], capture_output=True)
        if head.returncode == 0 and (target / '.git/index').exists():
            raise RuntimeError(f'refusing to change a dirty checkout: {target}')
    subprocess.run(['git', '-C', str(target), 'fetch', 'origin', entry['commit']], check=True)
    subprocess.run(['git', '-C', str(target), 'checkout', '--detach', entry['commit']], check=True)
    print(entry['directory'], entry['commit'])
