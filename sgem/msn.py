"""Оценка визуальной эквивалентности сопоставленных компонент с помощью SGEM-MSN."""

import base64
import os
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

GLYPH_THRESHOLD = 0.90
MODELS = ("SGEM-MSN",)


class SGEMMSN(nn.Module):
    """Архитектура SGEM-MSN для инференса."""

    def __init__(self):
        super().__init__()
        layers = []
        for a, b in [(1, 16), (16, 32), (32, 64)]:
            layers.extend(
                [
                    nn.Conv2d(a, b, 3, padding=1, bias=False),
                    nn.BatchNorm2d(b),
                    nn.ReLU(),
                    nn.MaxPool2d(2),
                ]
            )
        self.encoder = nn.Sequential(
            *layers, nn.Flatten(), nn.Linear(576, 128), nn.BatchNorm1d(128)
        )
        self.block = nn.Sequential(
            nn.Conv2d(32, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
        )
        self.head = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))
        self.extra = nn.Sequential(nn.Linear(240, 48), nn.ReLU(), nn.Linear(48, 1))

    def forward(self, pairs):
        x = pairs.reshape(-1, 1, 24, 24).float() / 255
        features = []
        for i, layer in enumerate(self.encoder):
            x = layer(x)
            if i == 7:
                x = x + self.block(x)
            if i in (3, 7, 11):
                features.append((x[::2] - x[1::2]).abs().mean((2, 3)))
        a, b = x[::2], x[1::2]
        logits = self.head((a - b).abs()) + self.extra(
            torch.cat([*features, a * b], dim=1)
        )
        return logits.flatten().sigmoid()


@lru_cache(maxsize=2)
def load_model(name):
    if name not in MODELS:
        raise ValueError(f"Unknown glyph model: {name}")
    default = Path(__file__).resolve().parents[1] / ".cache/resources/SGEM-MSN/SGEM-MSN.pt"
    path = Path(os.environ.get("SGEM_MSN_PATH", default)).expanduser()
    if not path.is_file():
        raise FileNotFoundError("Укажите файл SGEM-MSN.pt через SGEM_MSN_PATH")
    if (
        sha256(path.read_bytes()).hexdigest()
        != os.environ.get("SGEM_TRAINED_SHA256","a365def4dd079ae5af98ba9e0996c1d30b0be31fcb53dbdf6407ded91988268b")
    ):
        raise ValueError("Контрольная сумма SGEM-MSN.pt не совпадает")
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    model = SGEMMSN()
    model.load_state_dict(
        {k: v for k, v in checkpoint["net"].items() if not k.startswith("classes.")}
    )
    return model.eval().to(memory_format=torch.channels_last)


def norm(a):
    x = 255 - a
    if x.max() < 45:
        return None
    x = np.uint8(x.astype(float) * 255 / x.max())
    u, v, w, h = cv2.boundingRect(np.uint8(x > 55))
    if not w * h:
        return None
    s = 22 / max(w, h)
    b = cv2.resize(
        x[v : v + h, u : u + w],
        (max(1, round(w * s)), max(1, round(h * s))),
        interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR,
    )
    out = np.zeros((24, 24), np.uint8)
    i, j = ((24 - n) // 2 for n in b.shape)
    out[i : i + b.shape[0], j : j + b.shape[1]] = b
    return out


def decode(encoded):
    data = base64.b64decode(encoded.split(",", 1)[1])
    gray = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError("Invalid component image")
    return norm(gray)


@torch.inference_mode()
def predict(pairs, model="SGEM-MSN"):
    net = load_model(model)
    return torch.cat(
        [net(batch) for batch in torch.from_numpy(pairs).split(64)]
    ).numpy()


class PairCache:
    def __init__(self, source, render, model):
        self.images = (source, render)
        self.model = model
        self.crops = {}
        self.scores = {}

    def crop(self, side, idx):
        if (side, idx) not in self.crops:
            images = self.images[side]
            self.crops[side, idx] = decode(
                images[idx] if idx in images else images[str(idx)]
            )
        return self.crops[side, idx]

    def batch(self, keys):
        inputs = {}
        for key in keys:
            if key in self.scores:
                continue
            pair = [self.crop(side, idx) for side, idx in enumerate(key)]
            if any(c is None for c in pair):
                self.scores[key] = None
            else:
                inputs[key] = pair
        if inputs:
            values = predict(np.array(list(inputs.values())), self.model)
            self.scores.update(zip(inputs, map(float, values), strict=True))

    def __call__(self, i, j):
        score = self.scores[i, j]
        return None if score is None else 1 - score


def verify(
    matching,
    source_images,
    render_images,
    threshold=GLYPH_THRESHOLD,
    *,
    model="SGEM-MSN",
    cache=None,
):
    if model not in MODELS or not 0 <= threshold <= 1:
        raise ValueError("Invalid glyph model or threshold")
    pairs = matching["pairs"] if matching["success"] else []
    results = []
    cache = cache or PairCache(source_images, render_images, model)
    keys = [(p["source_id"], p["render_id"]) for p in pairs]
    cache.batch(keys)
    for i, j in keys:
        value = cache.scores[i, j]
        results.append(
            dict(
                source_id=i,
                render_id=j,
                usable=value is not None,
                score=value or 0.0,
                accepted=value is not None and value >= threshold,
            )
        )
    confirmed = sum(p["accepted"] for p in results)
    accepted = bool(results) and confirmed == len(results)
    return dict(
        model=model,
        threshold=threshold,
        pairs=results,
        confirmed=confirmed,
        accepted=accepted,
        minimum=min((p["score"] for p in results), default=None),
        status=("passed" if accepted else "review") if results else "skipped",
    )
