import numpy as np
import torch
from torch import nn


class Siamese(nn.Module):
    def __init__(self, n):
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
        self.classes = nn.Linear(128, n)
        self.head = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))


@torch.no_grad()
def score(net, x):
    net.eval()
    return torch.cat(
        [net(b)[0].sigmoid() for b in torch.from_numpy(x).split(256)]
    ).numpy()


def metrics(p, y, t):
    def rankdata(p):
        _, idx, c = np.unique(p, return_inverse=True, return_counts=True)
        return (c.cumsum() - (c - 1) / 2)[idx]

    n = int(y.sum())
    auc = (rankdata(p)[y].sum() - n * (n + 1) / 2) / (n * (len(y) - n))
    return dict(
        auc=float(auc),
        tp=int(sum(p[y] >= t)),
        fp=int(sum(p[~y] >= t)),
        positive=n,
        negative=len(y) - n,
    )


class Matcher(Siamese):
    def __init__(self):
        super().__init__(306)
        self.block = nn.Sequential(
            nn.Conv2d(32, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
        )
        nn.init.zeros_(self.block[-1].weight)
        self.extra = nn.Sequential(
            nn.Linear(16 + 32 + 64 + 128, 48), nn.ReLU(), nn.Linear(48, 1)
        )
        nn.init.zeros_(self.extra[-1].weight)
        nn.init.zeros_(self.extra[-1].bias)

    def encode(self, x):
        a = x.reshape(-1, 1, 24, 24).float() / 255
        a = a.contiguous(memory_format=torch.channels_last)
        maps = []
        for i, layer in enumerate(self.encoder):
            a = layer(a)
            if i == 7:
                a = a + self.block(a)
            if i in (3, 7, 11):
                maps.append(a)
        return a, maps

    def pair(self, z, maps, i, j):
        pred = self.head((z[i] - z[j]).abs())
        if maps:
            features = [(a[i] - a[j]).abs().mean((2, 3)) for a in maps]
            pred = pred + self.extra(torch.cat(features + [z[i] * z[j]], 1))
        return pred.flatten()

    def forward(self, x):
        z, maps = self.encode(x)
        return self.pair(
            z, maps, slice(None, None, 2), slice(1, None, 2)
        ), self.classes(z)
