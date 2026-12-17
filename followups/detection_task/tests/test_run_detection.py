import pandas as pd
import pytest

import freeze
from det_config import NO, YES
from run_detection import todo

torch = pytest.importorskip('torch')
cuda_only = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA')


def test_todo_skips_done_keys():
    runs = pd.DataFrame(dict(key=['a', 'b', 'c']))
    assert todo(runs, {'b'}).key.tolist() == ['a', 'c']


def test_freeze_refuses_with_data(tmp_path, monkeypatch):
    monkeypatch.setattr(freeze, 'OUT', tmp_path)
    (tmp_path / 'behaviour.csv').write_text('x')
    with pytest.raises(SystemExit, match='already exist'):
        freeze.main()


def test_main_run_refuses_without_freeze(tmp_path, monkeypatch):
    import run_detection
    monkeypatch.setattr(run_detection, 'HERE', tmp_path)
    with pytest.raises(SystemExit, match='FROZEN'):
        run_detection.main_run()


@cuda_only
def test_yes_no_single_tokens():
    from run_symmetric import load_model, token_ids
    _, processor, _ = load_model()
    assert len(token_ids(processor, YES + NO)) == 6
