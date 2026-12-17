import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip('torch')
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA')

from config import REF_PROMPT, ROOT, token_words


@pytest.fixture(scope='module')
def loaded():
    import run_symmetric as rs
    model, processor, rp = rs.load_model()
    return rs, model, processor, rp


def test_forward_matches_run_paligemma(loaded):
    rs, model, processor, rp = loaded
    meta = pd.read_csv(ROOT / 'experiment_results/activations_20260212_093919_metadata.csv')
    paths = [str(ROOT / 'mooney_stimuli' / p) for p in meta.output_path.iloc[[0, 5, 9000]]]
    pos = rs.token_ids(processor, token_words('face'))
    neg = rs.token_ids(processor, token_words('object'))
    rp_ids = {t: i for t, i in zip(token_words('face') + token_words('object'), pos + neg)}
    for p in paths:
        lm, enc, row = rs.forward(model, processor, p, REF_PROMPT, pos, neg)
        lm0, enc0, row0 = rp.run_one(model, processor, rp_ids, p)
        assert abs(row['p_pos'] - row0['p_face_norm']) < 1e-6
        assert lm.shape == (19, 2048) and enc.shape == (4, 1152)
        assert np.allclose(lm, lm0, atol=1e-3) and np.allclose(enc, enc0, atol=1e-3)
