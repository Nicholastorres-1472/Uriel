# Makes clipLabels.npz, the descriptions CLIP compares each crop with.
# To add an object, add a line to OBJECTS and run: .venv/bin/python makeClipLabels.py
import json
import re

import mlx.core as mx
import numpy as np

from clipModel import CLIPFOLDER, ClipText, loadClip

TEMPLATES = ["a photo of {}.", "a blurry photo of {}.", "a low resolution photo of {}.", "a close-up of {}.", "a small photo of {}."]
FLYING = ["a photo of {} flying in the air.", "a blurry photo of {} moving fast."]

# Name shown on screen: what it can look like, and whether it can fly
OBJECTS = {
    "ball": (["a ball", "a tennis ball", "a round rubber ball", "a green ball", "a blue ball", "a sports ball"], True),
    "cat": (["a cat", "a kitten", "the face of a cat"], False),
    "drone": (["a drone", "a quadcopter drone", "a small drone with propellers"], True),
    "human": (["a person", "a man", "a woman", "the face of a person", "a human hand", "people sitting"], False),
    "balloon": (["a balloon", "a party balloon", "a helium balloon on a string"], True),
}

# Things that flicker in the background. A crop that looks more like one of these gets a low confidence
BACKGROUND = [
    "a shadow on a wall", "a blank wall", "a ceiling fan blade", "an office chair", "black mesh fabric", "a crumpled blanket",
    "a pillow", "a wooden stool", "a table edge", "a ceiling light", "a drawer handle", "a floor", "a cable",
    "a dark blurry background", "an empty background", "a computer monitor", "clothes", "a door",
]


class Tokenizer:
    def __init__(self):
        with open(f"{CLIPFOLDER}/vocab.json") as f:
            self.vocab = json.load(f)
        with open(f"{CLIPFOLDER}/merges.txt") as f:
            pairs = [tuple(line.split()) for line in f.read().split("\n")[1:]]
        self.ranks = {pair: i for i, pair in enumerate(pairs) if len(pair) == 2}

    def word(self, word):
        parts = list(word[:-1]) + [word[-1] + "</w>"]
        while len(parts) > 1:
            rank, i = min((self.ranks.get((parts[i], parts[i + 1]), float("inf")), i) for i in range(len(parts) - 1))
            if rank == float("inf"):
                break
            parts[i:i + 2] = [parts[i] + parts[i + 1]]
        return [self.vocab[part] for part in parts]

    # Always 77 tokens long, MLX gave wrong results on the GPU for texts of 8 tokens or fewer
    def __call__(self, texts):
        rows = []
        for text in texts:
            words = re.findall(r"[a-z]+|[0-9]|[^\sa-z0-9]+", text.lower())
            tokens = [self.vocab["<|startoftext|>"]] + [t for word in words for t in self.word(word)] + [self.vocab["<|endoftext|>"]]
            rows.append(tokens + [0] * (77 - len(tokens)))
        return mx.array(rows)


if __name__ == "__main__":
    model, tokenizer = loadClip(ClipText()), Tokenizer()

    # One embedding for each thing, the average of all its descriptions
    def describe(names, templates):
        average = model(tokenizer([template.format(name) for name in names for template in templates])).mean(axis=0)
        return np.array(average / mx.linalg.norm(average))

    objects = [describe(names, TEMPLATES + FLYING if canFly else TEMPLATES) for names, canFly in OBJECTS.values()]
    background = [describe([name], TEMPLATES) for name in BACKGROUND]
    np.savez("clipLabels.npz", names=np.array(list(OBJECTS)), embeddings=np.stack(objects + background))
    print(f"Saved {len(OBJECTS)} objects and {len(BACKGROUND)} background descriptions")
