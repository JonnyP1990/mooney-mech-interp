"""Score a manifest of (image, prompt) rows with PaliGemma or Qwen.

Usage (from the project root):
  python reviewer_checks/tier4/run4.py <manifest.csv> <out.csv> paligemma|qwen

Writes the manifest columns plus p (normalised P(positive answer)) and mass
(probability on the answer tokens). Resumes from <out.csv>. The answer
tokens used for each prompt are printed at start-up.
"""
from pathlib import Path
import sys

import pandas as pd
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tier3"))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from prompts4 import PROMPTS, QWEN_SUFFIX


def main(manifest, out_csv, model_name):
    man = pd.read_csv(manifest, dtype={'source': str, 'stem': str})
    out = Path(out_csv)
    done = set(pd.read_csv(out, usecols=['key']).key) if out.exists() else set()
    todo = man[~man.key.isin(done)]
    if model_name == 'paligemma':
        import run_paligemma as rp
        import score
        model, processor, _ = rp.load()
        ids = {k: (score.token_ids(processor, pos), score.token_ids(processor, neg))
               for k, (_, pos, neg) in PROMPTS.items()}
        fn = lambda r: score.two_way(model, processor, r.path, '<image>' + PROMPTS[r.prompt][0], *ids[r.prompt])
    else:
        import qwen_score as qs
        model, processor = qs.load()
        ids = {k: (qs.token_ids(processor, pos), qs.token_ids(processor, neg))
               for k, (_, pos, neg) in PROMPTS.items()}
        fn = lambda r: qs.two_way(model, processor, r.path, PROMPTS[r.prompt][0] + QWEN_SUFFIX.get(r.prompt, ''),
                                  *ids[r.prompt])
    for k in sorted(set(man.prompt)):
        print(model_name, k, 'pos', [processor.tokenizer.decode([i]) for i in ids[k][0]],
              'neg', [processor.tokenizer.decode([i]) for i in ids[k][1]], flush=True)
    rows = []
    for i, r in enumerate(tqdm(todo.itertuples(index=False), total=len(todo), mininterval=60)):
        p, mass = fn(r)
        rows.append({**r._asdict(), 'p': p, 'mass': mass})
        if len(rows) == 500 or i == len(todo) - 1:
            pd.DataFrame(rows).to_csv(out, mode='a', header=not out.exists(), index=False)
            rows = []
    print('wrote', out, flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:4])
