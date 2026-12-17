"""Score PaliGemma on an arbitrary two-way prompt (same model and precision as run_paligemma.py)."""
from pathlib import Path
import sys

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_paligemma as rp

YES, NO = ['yes', 'Yes', 'YES'], ['no', 'No', 'NO']


def token_ids(processor, words):
    ids = []
    for w in words:
        enc = processor.tokenizer.encode(w, add_special_tokens=False)
        assert len(enc) == 1, f'{w!r} is not a single token'
        ids.append(enc[0])
    return ids


@torch.no_grad()
def two_way(model, processor, image, prompt, pos_ids, neg_ids):
    """Return (P(pos) normalised over pos+neg tokens, answer mass)."""
    if not isinstance(image, Image.Image):
        image = Image.open(image)
    inputs = processor(text=prompt, images=image.convert('RGB'), return_tensors='pt').to(rp.DEVICE)
    inputs['pixel_values'] = inputs['pixel_values'].to(torch.float16)
    probs = torch.softmax(model(**inputs).logits[0, -1].float(), -1)
    p, n = probs[pos_ids].sum().item(), probs[neg_ids].sum().item()
    return p / (p + n), p + n
