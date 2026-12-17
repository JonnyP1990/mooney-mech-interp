#!/bin/zsh
# Tier-3 run queue (from the project root). Each step resumes if rerun.
set -e
PY=.venv/bin/python
T=reviewer_checks/tier3
for m in thatcher identity prompts; do
  $PY $T/run_prompts.py $T/manifest_$m.csv $T/runs/paligemma_$m.csv paligemma
done
awk -F, 'NR==1 || $3=="face"' $T/manifest_thatcher.csv > $T/runs/thatcher_faces_list.csv
$PY reviewer_checks/run_paligemma.py $T/runs/thatcher_faces_list.csv $T/runs/thatcher_repr
$PY $T/run_prompts.py $T/manifest_qwen_gate.csv $T/runs/qwen_gate.csv qwen
$PY -c "import pandas as pd; s=pd.read_csv('reviewer_checks/tier2/stimuli/stimulus_list.csv'); s['prompt']='faceobj'; s.to_csv('$T/runs/tier2_qwen_manifest.csv', index=False)"
$PY $T/run_prompts.py $T/runs/tier2_qwen_manifest.csv $T/runs/qwen_tier2.csv qwen
for m in thatcher identity; do
  $PY $T/run_prompts.py $T/manifest_$m.csv $T/runs/qwen_$m.csv qwen
done
echo ALL DONE
