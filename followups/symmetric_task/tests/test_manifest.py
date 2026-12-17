from pathlib import Path

from make_manifest import build_runs, build_sources, paper_stems

CATS = ['face', 'car', 'house', 'chair', 'tv']


def test_sources_counts_split_and_no_paper_faces():
    s = build_sources()
    assert s.groupby('category').size().to_dict() == {c: 100 for c in CATS}
    assert (s.groupby('category').split.value_counts().unstack()['cal'] == 50).all()
    assert not set(s[s.category == 'face'].stem) & paper_stems()
    assert s.stem.is_unique
    assert build_sources().equals(s)


def test_runs_prompts_and_paths():
    r = build_runs(build_sources())
    assert r.key.is_unique and len(r) == 11600
    assert r.path.map(lambda p: Path(p).exists()).all()
    fc = r[r.run == 'face-car']
    assert list(fc[fc.order == 0].prompt.unique()) == ['<image>Is this a FACE or CAR?']
    assert list(fc[fc.order == 1].prompt.unique()) == ['<image>Is this a CAR or FACE?']
    assert set(fc.category) == {'face', 'car'}
    assert set(r[r.run == 'car-house'].category) == {'car', 'house'}
    ref = r[r.run == 'ref']
    assert set(ref.category) == set(CATS)
    assert list(ref.prompt.unique()) == ['<image>Is this a FACE or OBJECT?']
    assert set(ref.order) == {0} and set(ref.neg_cat) == {'object'}
    assert set(r.condition) == {'gray_up', 'gray_inv', 'mooney_up', 'mooney_inv'}
    assert r[(r.category == 'car') & (r.condition == 'mooney_inv')].path.str.endswith('flipped.jpg').all()
    assert r[(r.category == 'face') & (r.condition == 'gray_inv')].path.str.endswith('flipped_gray.png').all()
