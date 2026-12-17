"""Prompts and answer words for tiers 2 and 3.

Each prompt maps to (question, positive words, negative words). The score is
P(positive) normalised over the positive and negative single tokens.
PaliGemma gets '<image>' + question; Qwen gets the question in a chat turn
after the image, with QWEN_SUFFIX appended where given.
"""
YES, NO = ['yes', 'Yes', 'YES'], ['no', 'No', 'NO']
FACE, OBJECT = ['face', 'FACE', 'Face'], ['object', 'OBJECT', 'Object']

PROMPTS = {
    'faceobj': ('Is this a FACE or OBJECT?', FACE, OBJECT),
    'face_present': ('Is there a face in this image? Answer yes or no.', YES, NO),
    'show_faceobj': ('Does this picture show a face or an object?', FACE, OBJECT),
    'oneword_faceobj': ('Answer with one word: face or object?', FACE, OBJECT),
    'face_distorted': ('Is this face distorted? Answer yes or no.', YES, NO),
    'image_distorted': ('Is this image distorted? Answer yes or no.', YES, NO),
    'same_person': ('Are these two photos of the same person? Answer yes or no.', YES, NO),
    'same_car': ('Are these two photos of the same car model? Answer yes or no.', YES, NO),
    'same_texture': ('Are these two photos of the same kind of texture? Answer yes or no.', YES, NO),
}
QWEN_SUFFIX = {'faceobj': ' Answer with one word.', 'show_faceobj': ' Answer with one word.'}
