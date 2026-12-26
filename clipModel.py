import mlx.core as mx
import mlx.nn as nn
import numpy as np

# OpenAI's CLIP ViT-B/32, converted for MLX (huggingface.co/mlx-community/clip-vit-base-patch32)
CLIPFOLDER = "VisionModels/clip-vit-base-patch32"


class ClipLayer(nn.Module):
    def __init__(self, size, heads):
        super().__init__()
        self.attention = nn.MultiHeadAttention(size, heads, bias=True)
        self.ln1 = nn.LayerNorm(size)
        self.ln2 = nn.LayerNorm(size)
        self.linear1 = nn.Linear(size, 4 * size)
        self.linear2 = nn.Linear(4 * size, size)

    def __call__(self, x, mask=None):
        y = self.ln1(x)
        x = x + self.attention(y, y, y, mask)
        y = self.linear1(self.ln2(x))
        return x + self.linear2(y * mx.sigmoid(1.702 * y))


class VisionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.class_embedding = mx.zeros((768,))
        self.patch_embedding = nn.Conv2d(3, 768, 32, 32, bias=False)
        self.position_embedding = mx.zeros((50, 768))
        self.pre_layernorm = nn.LayerNorm(768)
        self.layers = [ClipLayer(768, 12) for _ in range(12)]
        self.post_layernorm = nn.LayerNorm(768)

    def __call__(self, images):
        x = self.patch_embedding(images)
        x = x.reshape(x.shape[0], -1, 768)
        first = mx.broadcast_to(self.class_embedding, (x.shape[0], 1, 768))
        x = self.pre_layernorm(mx.concatenate([first, x], axis=1) + self.position_embedding)
        for layer in self.layers:
            x = layer(x)
        return self.post_layernorm(x[:, 0])


class TextModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding = nn.Embedding(49408, 512)
        self.position_embedding = mx.zeros((77, 512))
        self.layers = [ClipLayer(512, 8) for _ in range(12)]
        self.final_layer_norm = nn.LayerNorm(512)

    def __call__(self, tokens):
        length = tokens.shape[1]
        x = self.token_embedding(tokens) + self.position_embedding[:length]
        mask = mx.tril(mx.ones((length, length))) > 0.5
        for layer in self.layers:
            x = layer(x, mask)
        # The end token has the highest number, its output describes the whole text
        return self.final_layer_norm(x)[mx.arange(tokens.shape[0]), tokens.argmax(-1)]


# Turns pictures (NHWC, RGB, 0 to 1) into embeddings that can be compared with text
class ClipImage(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision_model = VisionModel()
        self.visual_projection = nn.Linear(768, 512, bias=False)
        self._mean = mx.array([0.48145466, 0.4578275, 0.40821073])
        self._std = mx.array([0.26862954, 0.26130258, 0.27577711])

    def __call__(self, images):
        x = self.visual_projection(self.vision_model((images - self._mean) / self._std))
        return x / mx.linalg.norm(x, axis=-1, keepdims=True)


class ClipText(nn.Module):
    def __init__(self):
        super().__init__()
        self.text_model = TextModel()
        self.text_projection = nn.Linear(512, 512, bias=False)

    def __call__(self, tokens):
        x = self.text_projection(self.text_model(tokens))
        return x / mx.linalg.norm(x, axis=-1, keepdims=True)


# Loads only the weights this half of the model needs
def loadClip(model):
    weights = np.load(f"{CLIPFOLDER}/weights.npz", allow_pickle=False)
    parts = ("vision_model.", "visual_projection.") if isinstance(model, ClipImage) else ("text_model.", "text_projection.")
    model.load_weights([(name, mx.array(weights[name])) for name in weights.files if name.startswith(parts)])
    model.eval()
    mx.eval(model.parameters())
    return model
