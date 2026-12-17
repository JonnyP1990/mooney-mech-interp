"""Score Qwen2.5-VL-7B-Instruct on two-way prompts (half precision, MPS).

Images are passed at their native 256x256 resolution (min = max pixels), and
the score is the next-token probability after the assistant turn begins,
normalised over the positive and negative answer tokens.
"""
import torch
from PIL import Image

MODEL_ID = 'Qwen/Qwen2.5-VL-7B-Instruct'
DEVICE = 'mps' if torch.backends.mps.is_available() else 'cpu'


def load():
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    processor = AutoProcessor.from_pretrained(MODEL_ID, min_pixels=256 * 256, max_pixels=256 * 256)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_ID, dtype=torch.float16, attn_implementation='sdpa').to(DEVICE).eval()
    return model, processor


def token_ids(processor, words):
    ids = []
    for w in words:
        enc = processor.tokenizer.encode(w, add_special_tokens=False)
        if len(enc) == 1:
            ids.append(enc[0])
    assert ids, words
    return ids


@torch.no_grad()
def two_way(model, processor, image, question, pos_ids, neg_ids):
    if not isinstance(image, Image.Image):
        image = Image.open(image)
    msgs = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': question}]}]
    text = processor.apply_chat_template(msgs, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image.convert('RGB')], return_tensors='pt').to(DEVICE)
    probs = torch.softmax(model(**inputs).logits[0, -1].float(), -1)
    p, n = probs[pos_ids].sum().item(), probs[neg_ids].sum().item()
    return p / (p + n), p + n
