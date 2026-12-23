"""Проверяет точные совпадения исходных и обрезанных изображений, происхождение данных и существенность изменений."""

import hashlib
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path

import cv2

base = Path(__file__).resolve().parents[1]


def normal(s):
    return "".join(s.split())


def sha(b):
    return hashlib.sha256(b).hexdigest()


def crop(path):
    a = cv2.imread(str(path), 0)
    _, mask = cv2.threshold(a, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    x, y, w, h = cv2.boundingRect(mask)
    return sha(str((w, h)).encode() + a[y : y + h, x : x + w].tobytes())


def audit(root, unimer):
    result = {}
    M = {}
    imgs = {}
    texts = {}
    for group in ("r20", "stress", "holdout"):
        p = root / "data" / group
        L = json.load(open(p / "manifest.json"))
        M[group] = L
        assert len(L) == len({r["id"] for r in L})
        changed = []
        keys = []
        src = []
        labels = []
        for r in L:
            a = p / r["source"]
            b = p / r["candidate"]
            c = p / r["control"]
            assert sha(a.read_bytes()) == r["source_sha256"]
            assert (r["reference"] == r["latex"]) == r["positive"]
            src.append(crop(a))
            labels.extend([normal(r["reference"]), normal(r["latex"])])
            keys.append((src[-1], crop(b)))
            if not r["positive"] and keys[-1][1] == crop(c):
                changed.append(r["id"])
        imgs[group] = set(src)
        texts[group] = set(labels)
        result[group] = dict(
            count=len(L),
            sources=len(set(src)),
            references=len(set(normal(r["reference"]) for r in L)),
            unique_raster_pairs=len(set(keys)),
            invisible=changed,
            mutations=Counter(r["error"] for r in L),
            manifest=sha((p / "manifest.json").read_bytes()),
        )
    h = M["holdout"]
    result["overlap"] = dict(
        cropped=len(imgs["holdout"] & (imgs["stress"] | imgs["r20"])),
        texts=len(texts["holdout"] & (texts["stress"] | texts["r20"])),
    )
    if unimer:
        with zipfile.ZipFile(unimer / "UniMER-Test.zip") as archive:
            T = {
                k: archive.read("UniMER-Test/" + k + ".txt").decode().splitlines()
                for k in ("spe", "cpe", "sce")
            }
            for r in h:
                if r["group"] == "syn":
                    continue
                assert sha(archive.read(r["path"])) == r["source_sha256"]
                assert T[r["group"]][int(r["id"][3:])].strip() == r["reference"]
        result["overlap"]["train"] = sum(
            normal(line) in texts["holdout"]
            for line in open(unimer / "UniMER-1M/train.txt")
        )
    return result


if __name__ == "__main__":
    report = audit(base, Path(sys.argv[1]) if len(sys.argv) > 1 else None)
    print(json.dumps(report, indent=2))
