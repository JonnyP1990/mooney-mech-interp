"""Record hashes of the design and analysis code before the main run (writes FROZEN.txt).

Refuses to run if any main-run data exist.
"""
import hashlib
import sys
from datetime import datetime, timezone

from det_config import HERE, MANIFEST, OUT, ROOT

SPEC = ROOT / 'docs/analysis-plans/2026-12-04-detection-task-design.md'


def main():
    if (OUT / 'behaviour.csv').exists() or any((OUT / 'acts').glob('*.npz')):
        sys.exit('main-run data already exist; refusing to freeze')
    files = [SPEC, HERE / 'det_config.py', HERE / 'det_measures.py', HERE / 'det_analyse.py', HERE / 'make_runs.py',
             OUT / 'runs.csv', MANIFEST, OUT / 'precheck.csv']
    lines = [datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')]
    for f in files:
        lines.append(f'{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(ROOT).as_posix()}')
    lines.append('NOTE: before the freeze only precheck.csv (answer mass and top-5 tokens for 20 images outside the '
                 'sample) was inspected; no behaviour on manifest images was collected.')
    (HERE / 'FROZEN.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
