#!/bin/zsh
# Tier-4 queue (from the project root). Each scoring step resumes if rerun.
set -e
PY=.venv/bin/python
T=reviewer_checks/tier4
i=0
for m in paligemma qwen; do
  i=$((i+1)); echo "stage $i/5"
  $PY $T/run4.py $T/manifest_calibration.csv $T/runs/${m}_calibration.csv $m
  $PY $T/calibrate.py $m
  if $PY -c "import json,sys; sys.exit(0 if json.load(open('$T/calibration_$m.json'))['final'] else 1)"; then :; else
    [ -f $T/manifest_calibration_ext.csv ] || $PY $T/make_stimuli_tier4.py calibration_ext
    $PY $T/run4.py $T/manifest_calibration_ext.csv $T/runs/${m}_calibration_ext.csv $m
    $PY $T/calibrate.py $m
  fi
  $PY $T/make_stimuli_tier4.py main $m
done
for m in paligemma qwen; do
  i=$((i+1)); echo "stage $i/5"
  $PY $T/run4.py $T/manifest_main_$m.csv $T/runs/${m}_main.csv $m
done
echo "stage 5/5"
$PY $T/tier4_results.py
echo ALL DONE
