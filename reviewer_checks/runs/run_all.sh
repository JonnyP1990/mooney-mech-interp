#!/bin/zsh
cd /Users/john/Projects/mooney-mech-interp
for s in orig jit rot mscr; do
  [ -f reviewer_checks/runs/$s.npz ] && continue
  .venv/bin/python reviewer_checks/run_paligemma.py reviewer_checks/runs/list_$s.csv reviewer_checks/runs/$s > reviewer_checks/runs/$s.log 2>&1 || exit 1
done
echo ALL DONE
