"""Record hashes of the design and code before the main run (writes FROZEN.txt).

Refuses to run if any main-run data exist.
"""
import hashlib
import sys
from datetime import datetime, timezone

from config import HERE, OUT, ROOT

FILES = [ROOT / 'docs/analysis-plans/2026-12-03-symmetric-task-design.md', HERE / 'config.py',
         HERE / 'measures.py', OUT / 'manifest.csv']
NOTE = ('Before freezing, a pipeline/resume test scored 4,760 rows (deleted before the main run); '
        'summary means from 900 of them were seen by the analyst (Mooney cars often answered "face" in face-car). '
        'No design element was changed after that.')


def main():
    if (OUT / 'behaviour.csv').exists() or any((OUT / 'acts').glob('*.npz')):
        sys.exit('main-run data already exist; refusing to freeze')
    lines = [datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')]
    for f in FILES:
        lines.append(f'{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(ROOT).as_posix()}')
    lines.append('NOTE: ' + NOTE)
    (HERE / 'FROZEN.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
