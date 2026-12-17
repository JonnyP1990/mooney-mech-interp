"""Constants for the symmetric categorisation task.

Spec: docs/superpowers/specs/2026-12-03-symmetric-task-design.md
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
STIM = ROOT / 'mooney_stimuli'
OUT = HERE / 'outputs'
SEED = 20261203

# category -> (folder prefix in mooney_stimuli, answer word); faces are digit-named folders
CATEGORIES = {
    'face': ('face', 'face'),
    'car': ('cars', 'car'),
    'house': ('homes', 'house'),
    'chair': ('armchairs', 'chair'),
    'tv': ('tvs', 'tv'),
}
FACE_PAIRS = [('face', 'car'), ('face', 'house'), ('face', 'chair'), ('face', 'tv')]
OBJECT_PAIRS = [('car', 'house'), ('chair', 'tv')]
N_PER_CATEGORY = 100

# condition -> file stem in each stimulus folder (faces .png, objects .jpg)
CONDITIONS = {'gray_up': 'gray', 'gray_inv': 'flipped_gray', 'mooney_up': 'mooney', 'mooney_inv': 'flipped'}

REF_PROMPT = '<image>Is this a FACE or OBJECT?'
REF_NEG_WORD = 'object'


def prompt_for(a, b):
    return f'<image>Is this a {CATEGORIES[a][1].upper()} or {CATEGORIES[b][1].upper()}?'


def answer_words(word):
    return [word, word.upper(), word.capitalize()]


def token_words(cat):
    return answer_words(REF_NEG_WORD if cat == 'object' else CATEGORIES[cat][1])


def run_name(a, b):
    return f'{a}-{b}'
