"""Сравнение визуальных методов на одних и тех же парах SGEM-Components с ручной и автоматической разметкой."""

import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from sgem.experiments import WEIGHTS
from sgem.msn import SGEMMSN, load_model
from sgem.training.network import Siamese, metrics

CACHE = Path(".cache/experiments")
OUT = Path("results/experiments")
# Номера строк с нуля в зафиксированной ручной выборке. По четыре совпадения с валидационной и обучающей выборками.
EXCLUDED = (50, 60, 68, 87, 91, 147, 193, 195)


def legacy(version):
    weights = CACHE / f"SGEM-MSN-Legacy-{version}.pt"
    state = torch.load(weights, map_location="cpu", weights_only=True)["net"]
    if version == "v4":
        model = SGEMMSN()
        state = {k: v for k, v in state.items() if not k.startswith("classes.")}
    else:
        model = Siamese(state["classes.weight"].shape[0])
    model.load_state_dict(state)
    return model.eval().to(memory_format=torch.channels_last)


@torch.inference_mode()
def predict(net, x):
    scores = []
    for batch in torch.from_numpy(x).split(64):
        if isinstance(net, Siamese):
            z = net.encoder(batch.reshape(-1, 1, 24, 24).float() / 255)
            scores.append(net.head((z[::2] - z[1::2]).abs()).flatten().sigmoid())
        else:
            scores.append(net(batch))
    return torch.cat(scores).numpy()


def geometric(u, i, j, threshold):
    from skimage.metrics import structural_similarity

    masks = np.repeat(np.repeat(np.uint8(u > threshold) * 255, 2, axis=1), 2, axis=2)
    contours = []
    for m in masks:
        c, _ = cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        e = cv2.drawContours(np.zeros_like(m), c, -1, 255, 1)
        contours.append((e > 0, cv2.distanceTransform(255 - e, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)))
    for left, r in zip(i, j):
        a, b = contours[left]
        c, d = contours[r]
        ds = np.r_[d[a], b[c]] / 48
        yield (
            structural_similarity(masks[left], masks[r], data_range=255),
            -ds.mean(),
            -np.quantile(ds, 0.95),
        )


@torch.inference_mode()
def external(x):
    import lpips
    import onnxruntime as ort

    u, idx = np.unique(x.reshape(-1, 24, 24), axis=0, return_inverse=True)
    i, j = idx.reshape(-1, 2).T
    for t in (0, 35):
        values = np.array(list(geometric(u, i, j, t))).T
        for label, scores in zip(("SSIM", "Chamfer", "HD95"), values):
            yield label + ("-35" if t else ""), scores

    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 4
    net = ort.InferenceSession(
        str(CACHE / "letter.onnx"), sess_options=opt, providers=["CPUExecutionProvider"]
    )
    images = [Image.fromarray(255 - a) for a in u]
    resized = np.stack(
        [np.asarray(a.resize((105, 105), Image.Resampling.BILINEAR), np.float32) for a in images]
    )
    z = (resized[:, None] / 255.0 - 0.922) / 0.2256
    v = np.concatenate([net.run(None, {"image": z[k : k + 32]})[0] for k in range(0, len(z), 32)])
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    yield "LETTER", (v[i] * v[j]).sum(1)

    torch.hub.set_dir(str(CACHE / "hub"))
    net = lpips.LPIPS(net="alex", version="0.1", verbose=False).eval()
    resized = np.stack([np.asarray(a.resize((96, 96), Image.Resampling.BICUBIC)) for a in images])

    def batch(ids):
        return torch.from_numpy(resized[ids]).float()[:, None].repeat(1, 3, 1, 1) / 127.5 - 1

    yield (
        "LPIPS",
        np.concatenate(
            [
                -net(batch(i[k : k + 32]), batch(j[k : k + 32])).flatten().numpy()
                for k in range(0, len(x), 32)
            ]
        ),
    )


def report(scores, y):
    if scores.shape != y.shape or not np.isfinite(scores).all():
        raise ValueError("Invalid pair scores")
    # Исключаем все пары с оценкой, равной оценке первого ложного срабатывания сверх лимита.
    cutoff = np.sort(scores[~y])[::-1][int(0.03 * sum(~y))]
    return metrics(scores, y, 0.90), np.mean(scores[y] > cutoff)


def boot(s, y, idx, m):
    # Вес каждой пары равен числу попаданий её исходной формулы в бутстрэп-выборку, в том числе при одинаковых оценках.
    order = np.argsort(s)
    z = s[order]
    pos = y[order]
    starts = np.r_[0, np.flatnonzero(np.diff(z)) + 1]
    out = []
    for b in np.array_split(m, 40):
        a = b[:, idx[order]]
        p = np.add.reduceat(a * pos, starts, axis=1)
        n = np.add.reduceat(a * ~pos, starts, axis=1)
        out.extend((p * (n.cumsum(1) - 0.5 * n)).sum(1) / p.sum(1) / n.sum(1))
    return np.array(out)


def main():
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    rng = np.random.default_rng(20261225)
    full = "--legacy" not in sys.argv
    prefix = "visual" if full else "legacy"
    with (
        (OUT / f"{prefix}.csv").open("w") as summary,
        (OUT / f"{prefix}-scores.csv").open("w") as raw,
    ):
        table, pairs = csv.writer(summary), csv.writer(raw)
        table.writerow(
            [
                "split",
                "method",
                "positive",
                "negative",
                "auc",
                "tpr3",
                "tp90",
                "fp90",
                "auc_lo",
                "auc_hi",
                "delta_msn_lo",
                "delta_msn_hi",
            ]
        )
        print("split  method                ROC AUC   T3 (%)    TP/FP @0.90")
        for part in ("test", "blind"):
            with np.load(CACHE / f"{part}.npz") as data:
                rows = np.arange(len(data["y"]))
                if part == "test":
                    rows = np.delete(rows, EXCLUDED)
                x, y = data["x"][rows], data["y"][rows]
                groups, idx = np.unique(data["group"][rows], return_inverse=True)
                if part == "blind":
                    ambiguous = (
                        np.array(
                            [
                                a.lower() == b.lower() and a.lower() in set("ckopsuvwxyz")
                                for a, b in data["tokens"]
                            ]
                        )
                        & ~y
                    )
            if (len(y), y.sum()) != ((262, 99) if part == "test" else (3002, 1501)):
                raise ValueError(f"Unexpected {part} split")
            scores = {"SGEM-MSN": predict(load_model("SGEM-MSN"), x)}
            for v in WEIGHTS:
                scores[f"SGEM-MSN-Legacy-{v}"] = predict(legacy(v), x)
            if full:
                scores["glyph-SNN"] = np.load(CACHE / f"glyph-{part}.npy")[rows]
                scores.update(external(x))
            if part == "test":
                pairs.writerow(["split", "index", "y", *scores])
            pairs.writerows((part, *row) for row in zip(rows, y, *scores.values(), strict=True))
            n = len(groups)
            draws = rng.multinomial(n, np.full(n, 1 / n), size=2000).astype(np.int32)
            base = boot(scores["SGEM-MSN"], y, idx, draws)
            for method, s in scores.items():
                m, t3 = report(s, y)
                counts = [m["tp"], m["fp"]] if method.startswith("SGEM") else ["", ""]
                sample = boot(s, y, idx, draws)
                ci = np.quantile([sample, base - sample], [0.025, 0.975], axis=1).T.flatten()
                table.writerow(
                    [
                        part,
                        method,
                        m["positive"],
                        m["negative"],
                        m["auc"],
                        t3,
                        *counts,
                        *ci,
                    ]
                )
                print(
                    f"{part:6} {method:21} {m['auc']:.4f}    {100 * t3:6.2f}    "
                    + (f"{counts[0]}/{counts[1]}" if counts[0] != "" else ""),
                    flush=True,
                )
            if part == "blind":
                s = scores["SGEM-MSN"]
                m = metrics(s[~ambiguous], y[~ambiguous], 0.90)
                print(
                    f"SGEM-MSN: {sum(ambiguous & (s >= 0.90))} FP on {sum(ambiguous)} case variants. "
                    f"Excluding them: AUC {m['auc']:.4f}, FP {m['fp']}."
                )
    print(OUT / f"{prefix}.csv")


if __name__ == "__main__":
    main()
