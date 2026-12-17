import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from det_config import OUT
from det_analyse import main


def synth(tmp_path, face_drop, obj_drop):
    """Targets at log-odds +3 and non-targets at -3; inverted Mooney targets lose face_drop (faces) or
    obj_drop (objects); N(0, 0.3) noise, seed 0. Writes tmp_path/behaviour.csv."""
    runs = pd.read_csv(OUT / 'runs.csv', dtype={'stem': str})
    rng = np.random.default_rng(0)
    z = np.where(runs.is_target, 3.0, -3.0)
    drop = np.where(runs.category == 'face', face_drop, obj_drop)
    z = z - np.where(runs.is_target & (runs.condition == 'mooney_inv'), drop, 0.0)
    z = z + rng.normal(0, 0.3, len(runs))
    runs.assign(p_pos=expit(z), mass=0.8).to_csv(tmp_path / 'behaviour.csv', index=False)


def test_analyse_holds(tmp_path):
    synth(tmp_path, face_drop=1.5, obj_drop=0.5)
    assert main(tmp_path, acts=False)['H1']['verdict'] == 'holds'


def test_analyse_equivalent(tmp_path):
    synth(tmp_path, face_drop=0.5, obj_drop=0.5)
    assert main(tmp_path, acts=False)['H1']['verdict'] == 'equivalent to zero'


def synth_acts(tmp_path, face_shrink, obj_shrink):
    """Pooled states (d = 8): each category has its own direction (+1); inverted Mooney targets keep only
    (1 - shrink) of it. Small noise. Written as one chunk in tmp_path/acts."""
    runs = pd.read_csv(OUT / 'runs.csv', dtype={'stem': str})
    rng = np.random.default_rng(1)
    cats = ['face', 'car', 'house', 'chair', 'tv']
    base = np.zeros((len(runs), 8))
    base[np.arange(len(runs)), runs.category.map(cats.index).to_numpy()] = 1.0
    shrink = np.where(runs.category == 'face', face_shrink, obj_shrink)
    base *= (1 - np.where(runs.condition == 'mooney_inv', shrink, 0.0))[:, None]
    lm = np.repeat(base[:, None, :], 19, 1) + rng.normal(0, 0.05, (len(runs), 19, 8))
    enc = np.repeat(base[:, None, :], 4, 1) + rng.normal(0, 0.05, (len(runs), 4, 8))
    (tmp_path / 'acts').mkdir()
    np.savez(tmp_path / 'acts' / 'chunk_0000.npz', keys=runs.key.to_numpy().astype(str), lm=lm.astype(np.float16),
             enc=enc.astype(np.float16))


@pytest.mark.parametrize('face_shrink,expected', [(0.5, 'holds'), (0.2, 'equivalent to zero')])
def test_analyse_representation(tmp_path, face_shrink, expected):
    synth(tmp_path, 1.0, 1.0)
    synth_acts(tmp_path, face_shrink=face_shrink, obj_shrink=0.2)
    res = main(tmp_path, acts=True)
    assert res['H3']['verdict'] == expected


def test_analyse_refuses_incomplete(tmp_path):
    synth(tmp_path, 1.0, 1.0)
    df = pd.read_csv(tmp_path / 'behaviour.csv', dtype={'stem': str})
    df.iloc[:-10].to_csv(tmp_path / 'behaviour.csv', index=False)
    with pytest.raises(SystemExit, match='10 rows missing'):
        main(tmp_path, acts=False)


def test_compare_reads_symmetric_outputs(tmp_path):
    from det_analyse import Log, compare
    from det_measures import image_z
    synth(tmp_path, 1.0, 0.5)
    say = Log()
    compare(image_z(pd.read_csv(tmp_path / 'behaviour.csv', dtype={'stem': str})), say)
    table = say[-1]
    assert 'category_pair' in table and 'face_object' in table and 'nan' not in table.split('\n', 3)[-1]
