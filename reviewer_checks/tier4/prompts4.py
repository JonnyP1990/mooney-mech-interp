"""Tier-4 prompts: (question, positive words, negative words). P(positive) is normalised
over the listed single tokens. For the forced choice the positive answer is 'left'."""
YES, NO = ['yes', 'Yes', 'YES'], ['no', 'No', 'NO']
LEFT, RIGHT = ['left', 'Left', 'LEFT'], ['right', 'Right', 'RIGHT']

PROMPTS = {
    'face_distorted': ('Is this face distorted? Answer yes or no.', YES, NO),
    'which_face_altered': ('One of these two faces has been altered. Which one is altered? Answer left or right.',
                           LEFT, RIGHT),
    'which_image_altered': ('One of these two images has been altered. Which one is altered? Answer left or right.',
                            LEFT, RIGHT),
}
QWEN_SUFFIX = {}
