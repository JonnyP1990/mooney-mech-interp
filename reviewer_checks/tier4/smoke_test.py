"""Pipeline checks before the tier-4 runs (Astra's pre-run review, point 7).

For each model: the exact rendered prompt and the position being scored, the
answer token ids in context, the model-input image size, determinism across
repeated calls (no carry-over), and the HF snapshot revision. Two calibration
images per prompt. Writes outputs/tier4_smoke_<model>.txt.
"""
from pathlib import Path
import sys

import pandas as pd
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'tier3'))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from prompts4 import PROMPTS  # noqa: E402


def snapshot(model_id):
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(model_id, local_files_only=True)).name


def main(model_name):
    man = pd.read_csv(HERE / 'manifest_calibration.csv', dtype={'source': str})
    ex = man.groupby('prompt').head(2)
    lines = []
    if model_name == 'paligemma':
        import run_paligemma as rp
        import score
        model, processor, _ = rp.load()
        lines.append(f'revision {snapshot(rp.MODEL_ID)}')
        for r in ex.itertuples():
            q, pos, neg = PROMPTS[r.prompt]
            ids = score.token_ids(processor, pos), score.token_ids(processor, neg)
            inputs = processor(text='<image>' + q, images=Image.open(r.path).convert('RGB'), return_tensors='pt')
            tail = processor.tokenizer.decode(inputs['input_ids'][0, -20:])
            ps = [score.two_way(model, processor, r.path, '<image>' + q, *ids) for _ in range(2)]
            lines.append(f'{r.prompt} | pixel_values {tuple(inputs["pixel_values"].shape)} | '
                         f'tail {tail!r} | ids {ids} | p {ps[0][0]:.6f} {ps[1][0]:.6f} mass {ps[0][1]:.3f}')
            assert abs(ps[0][0] - ps[1][0]) < 1e-6
    else:
        import qwen_score as qs
        model, processor = qs.load()
        lines.append(f'revision {snapshot(qs.MODEL_ID)}')
        for r in ex.itertuples():
            q, pos, neg = PROMPTS[r.prompt]
            ids = qs.token_ids(processor, pos), qs.token_ids(processor, neg)
            msgs = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': q}]}]
            text = processor.apply_chat_template(msgs, add_generation_prompt=True)
            inputs = processor(text=[text], images=[Image.open(r.path).convert('RGB')], return_tensors='pt')
            ps = [qs.two_way(model, processor, r.path, q, *ids) for _ in range(2)]
            lines.append(f'{r.prompt} | image_grid_thw {inputs["image_grid_thw"].tolist()} | '
                         f'text tail {text[-120:]!r} | ids {ids} | p {ps[0][0]:.6f} {ps[1][0]:.6f} mass {ps[0][1]:.3f}')
            assert abs(ps[0][0] - ps[1][0]) < 1e-6
    txt = '\n'.join(lines)
    (HERE / 'outputs').mkdir(exist_ok=True)
    (HERE / f'outputs/tier4_smoke_{model_name}.txt').write_text(txt + '\n')
    print(txt)


if __name__ == '__main__':
    main(sys.argv[1])
