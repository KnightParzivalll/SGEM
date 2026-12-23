import hashlib
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from .network import Matcher, metrics, score


def annotated(root, split):
    d = np.load(root / (split + ".npz"))
    return d["x"], d["y"]


def augment(a):
    if random.random() < 0.30:
        n = random.randint(8, 20)
        a = cv2.resize(cv2.resize(a, (n, n), interpolation=cv2.INTER_AREA), (24, 24))
    if random.random() < 0.50:
        op = random.choice([cv2.dilate, cv2.erode])
        b = op(a, np.ones((3, 3), np.uint8))
        amount = random.uniform(0.18, 0.76)
        if b.sum() > 0.08 * a.sum():
            a = cv2.addWeighted(a, 1 - amount, b, amount, 0)
    if random.random() < 0.28:
        slope = random.uniform(-0.135, 0.135)
        m = np.float32(
            [
                [1, slope, -11.5 * slope + random.uniform(-0.6, 0.6)],
                [0, 1, random.uniform(-0.6, 0.6)],
            ]
        )
        a = cv2.warpAffine(a, m, (24, 24))
    if random.random() < 0.25:
        a = cv2.convertScaleAbs(a, alpha=random.uniform(0.82, 1.35))
    if random.random() < 0.15:
        a = cv2.GaussianBlur(a, (3, 3), 0.65)
    return a


def quality(net, tests):
    out = {}
    q = 0
    for name, (x, y) in tests.items():
        p = score(net, x)
        r = metrics(p, y, 0.9)
        cut = np.sort(p[~y])[::-1][int(0.03 * sum(~y))]
        r["tpr03"] = float(np.mean(p[y] > cut))
        q += (
            0.4 * r["auc"]
            + 0.3 * r["tpr03"]
            + 0.3 * (r["tp"] / r["positive"] - 3 * r["fp"] / r["negative"])
        )
        out[name] = r
    return float(q / 2), out


def run(data: Path, output: Path, seed: int, steps: int):
    torch.set_num_threads(3)
    output.mkdir(parents=True, exist_ok=False)
    tag = "metric"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    net = Matcher().to(memory_format=torch.channels_last)
    d = np.load(data / "clean.npz")
    x, labels, s = [d[k] for k in ("x", "y", "src")]
    classes, y = np.unique(labels, return_inverse=True)
    if len(classes) != 306:
        raise ValueError("Ожидается 306 классов SGEM-Components")
    ref = np.char.startswith(s, "tex:") | np.char.startswith(s, "cm:")
    groups = [np.where(y == i)[0] for i in range(len(classes))]
    refs = [g[ref[g]] if ref[g].any() else g for g in groups]
    centers = np.stack([x[g].mean(0).flatten() for g in refs])
    conflict = np.eye(len(classes), dtype=bool)
    for a in "ckopsuvwxyz":
        idx = np.where(np.char.lower(classes) == a)[0]
        conflict[np.ix_(idx, idx)] = True
    mx, my = annotated(data, "train")

    val = np.load(data / "val.npz")
    tests = {"manual": annotated(data, "validation"), "fonts": (val["x"], val["y"])}
    distances = (
        torch.cdist(
            torch.from_numpy(centers).double(), torch.from_numpy(centers).double()
        )
        .float()
        .numpy()
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.00065)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00008)
    start = time.perf_counter()
    best = -100
    history = output / "history.jsonl"
    for step in range(steps + 1):
        if step % 200 == 0 or step == steps:
            q, stats = quality(net, tests)
            row = dict(
                tag=tag, step=step, q=q, elapsed=time.perf_counter() - start, **stats
            )
            with history.open("a") as f:
                print(json.dumps(row), file=f)
            print(f"{step}/{steps} Q={q:.6f}", flush=True)
            if step and q > best:
                best = q
                torch.save(
                    dict(
                        net=net.state_dict(),
                        arch="multi",
                        mode=tag,
                        seed=seed,
                        step=step,
                        steps=steps,
                        threshold=0.9,
                        classes=classes.tolist(),
                    ),
                    output / "SGEM-MSN.pt",
                )
            if step == steps:
                break
        net.train()
        ids = np.random.randint(len(x), size=64)
        ids[:44] = [random.choice(random.choice(groups)) for _ in range(44)]
        cls = y[ids]
        pos = [
            random.choice((refs if random.random() < 0.54 else groups)[i]) for i in cls
        ]
        mids = np.random.randint(len(my), size=12)
        b = np.concatenate([x[ids], x[pos], mx[mids].reshape(-1, 24, 24)])
        for i in range(len(b)):
            if i < 64 or random.random() < 0.25:
                b[i] = augment(b[i])
        z, maps = net.encode(torch.from_numpy(b))
        za = F.normalize(z[:64])
        zb = F.normalize(z[64:128])
        sim = za @ zb.T
        invalid = torch.from_numpy(conflict[cls[:, None], cls])
        # 48 близких классов и 16 случайных отрицательных примеров.
        dist = torch.tensor(distances[cls[:, None], cls], dtype=torch.float32)
        choice = -dist
        choice[48:] = torch.rand(16, 64)
        neg = choice.masked_fill(invalid, -1e9).argmax(1)
        a = torch.arange(64)
        m = torch.arange(128, len(b), 2)
        i = torch.cat([a, a, m])
        j = torch.cat([a + 64, neg + 64, m + 1])
        logits = net.pair(z, maps, i, j)
        truth = torch.tensor(
            np.r_[np.ones(64), np.zeros(64), my[mids]], dtype=torch.float32
        )
        pair = F.binary_cross_entropy_with_logits(logits, truth, reduction="none")
        loss = pair.mean() + 0.20 * F.cross_entropy(
            net.classes(z[:128]), torch.tensor(np.tile(cls, 2))
        )
        # Исключаем близкие варианты регистра из отрицательных пар.
        scores = (sim / 0.1).masked_fill(
            invalid & ~torch.eye(64, dtype=torch.bool), -1e4
        )
        loss = loss + 0.10 * (F.cross_entropy(scores, a) + F.cross_entropy(scores.T, a))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    weights = output / "SGEM-MSN.pt"
    (output / "SHA256SUMS").write_text(
        hashlib.sha256(weights.read_bytes()).hexdigest() + "  SGEM-MSN.pt\n"
    )
    print(weights, best, flush=True)
