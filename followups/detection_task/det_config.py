"""Constants for the category detection task.

Spec: docs/superpowers/specs/2026-12-04-detection-task-design.md
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / 'outputs'
SYM = HERE.parent / 'symmetric_task'
if str(SYM) not in sys.path:
    sys.path.append(str(SYM))   # after this folder, so det_* names win
MANIFEST = SYM / 'outputs' / 'manifest.csv'

TASKS = ['face', 'car', 'house', 'chair', 'tv']
WORDS = {'face': 'FACE', 'car': 'CAR', 'house': 'HOUSE', 'chair': 'CHAIR', 'tv': 'TV'}
YES = ['yes', 'YES', 'Yes']
NO = ['no', 'NO', 'No']
CONDITIONS = ['gray_up', 'gray_inv', 'mooney_up', 'mooney_inv']

SESOI = 0.25          # behaviour, log-odds
REP_MARGIN = 0.0411   # 0.25 x 0.165 (symmetric_task/outputs/results.txt)
AUC_MIN = 0.75
MASS_MIN = 0.3
REP_SITES = ['lm13', 'enc27']
N_BOOT = 2000


def prompt_for(task):
    return f'<image>Is there a {WORDS[task]} in this image?'
