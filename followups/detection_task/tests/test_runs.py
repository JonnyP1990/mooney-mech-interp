from pathlib import Path

import pandas as pd

from det_config import MANIFEST, TASKS, prompt_for
from make_runs import build_runs


def test_prompts():
    assert prompt_for('face') == '<image>Is there a FACE in this image?'
    assert prompt_for('tv') == '<image>Is there a TV in this image?'


def test_build_runs_shape():
    runs = build_runs(pd.read_csv(MANIFEST, dtype={'stem': str}))
    assert len(runs) == 10_000 and runs.key.is_unique
    assert (runs.groupby('task').size() == 2000).all()
    t = runs[runs.condition == 'mooney_up']
    assert (t.groupby('task').is_target.sum() == 100).all()
    assert set(runs.prompt) == {prompt_for(k) for k in TASKS}
    assert runs.path.map(lambda p: Path(p).exists()).all()
