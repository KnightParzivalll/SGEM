"""Таблица X. Из UniMER-1M загружаются только PNG-файлы, указанные в индексе."""

import csv
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import sleep
from urllib.request import Request, urlopen

import cv2
import numpy as np
import pypdfium2 as pdf
import torch

from sgem import structure
from sgem.recovery import compare_guarded
from sgem.resources import check

URL = (
    "https://huggingface.co/datasets/wanderkid/UniMER_Dataset/resolve/"
    "2343ddd963290469da36ca83e3a56c66e068add9/UniMER-1M.zip"
)
CACHE = Path(".cache/experiments/structure").resolve()
INDEX = Path(__file__).with_name("cases.json")


def source(item):
    key, entry = item
    name = f"{int(key):07}.png"
    path = CACHE / name
    if local := os.environ.get("SGEM_UNIMER_IMAGES"):
        path = Path(local) / name
    if (
        local
        or "--offline" in sys.argv
        or (path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha"])
    ):
        check(path, entry["sha"])
        return path
    # В этой версии ZIP-архива заголовок занимает 30 байт, имя файла и дополнительные поля — по 28 байт.
    start = entry["offset"] + 86
    length = entry["size"]
    end = start + length - 1
    request = Request(URL, headers={"Range": f"bytes={start}-{end}"})
    for attempt in range(4):
        try:
            with urlopen(request, timeout=60) as response:
                if (
                    response.status != 206
                    or response.headers.get("Content-Range") != f"bytes {start}-{end}/1983641138"
                ):
                    raise ValueError(f"UniMER-1M: сервер не поддержал Range для {name}")
                data = response.read(length + 1)
            if len(data) != length:
                raise OSError("Неполный ответ UniMER-1M")
            if entry["mode"] == 8:
                data = zlib.decompress(data, -15)
            if hashlib.sha256(data).hexdigest() != entry["sha"]:
                raise ValueError(f"UniMER-1M: SHA-256 не совпадает для {name}")
            with tempfile.NamedTemporaryFile(dir=CACHE, delete=False) as tmp:
                tmp.write(data)
            Path(tmp.name).replace(path)
            return path
        except OSError:
            if attempt == 3:
                raise
            sleep(2**attempt)


def render(batch, folder):
    header = r"\documentclass{article}\usepackage{amsmath,amssymb}\pagestyle{empty}\begin{document}"
    pages = [r"\noindent $" + latex + r"$\newpage" for _, _, latex, _ in batch]
    tex = folder / "batch.tex"
    tex.write_text("\n".join([header, *pages, r"\end{document}"]))
    proc = subprocess.run(
        [
            Path("tools/tectonic").resolve(),
            *(["--only-cached"] if "--offline" in sys.argv else []),
            "--untrusted",
            "batch.tex",
        ],
        env=dict(
            os.environ,
            XDG_CACHE_HOME=str(CACHE),
            TECTONIC_CACHE_DIR=str(Path(".cache/tectonic").resolve()),
        ),
        cwd=folder,
        capture_output=True,
        check=False,
        timeout=420,
    )
    if proc.returncode:
        raise RuntimeError(proc.stderr.decode(errors="replace")[-1500:])
    with pdf.PdfDocument(tex.with_suffix(".pdf")) as doc:
        if len(doc) != len(batch):
            raise ValueError("Unexpected page count")
        for idx, (src, kind, _, sha) in enumerate(batch):
            bitmap = doc[idx].render(scale=300 / 72, grayscale=True, crop=(90, 525, 12, 100))
            img = np.array(bitmap.to_pil())
            x, y, w, h = cv2.boundingRect(255 - img)
            crop = img[y - 2 : y + h + 2, x - 2 : x + w + 2]
            if hashlib.sha256(crop.tobytes()).hexdigest() != sha:
                raise ValueError(f"Different render: {src.stem} {kind}")
            if not cv2.imwrite(str(folder / f"{src.stem}-{kind}.png"), crop):
                raise OSError("Could not save render")


def one(job):
    from unittest.mock import patch

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    src, kind, latex, folder = job
    dst = folder / f"{src.stem}-{kind}.png"
    score = structure.score

    def reduced(d, *args, **kwargs):
        return score(dict(d, cell=0), *args, **kwargs)

    # Отключаем вклад расхождений между ячейками при первоначальной проверке и всех повторных сопоставлениях.
    with patch.object(structure, "score", reduced):
        before = compare_guarded(src, dst, latex)[2]["final_accepted"]
    after = compare_guarded(src, dst, latex)[2]["final_accepted"]
    return (
        int(src.stem),
        kind,
        int(kind in ("same", "space", "padding")),
        int(before),
        int(after),
    )


def main():
    from concurrent.futures import ProcessPoolExecutor

    check(INDEX, "2b162f0a89f5e32f79d7026618a0a82f0ed6a26a312e9ab95fca3df2ac28dbd3")
    records = json.loads(INDEX.read_text())
    CACHE.mkdir(parents=True, exist_ok=True)
    print("UniMER-1M: 318 PNG", flush=True)
    with ThreadPoolExecutor(5) as pool:
        paths = list(pool.map(source, records.items()))
    batch = [
        (p, k, *case)
        for p, r in zip(paths, records.values(), strict=True)
        for k, case in r["cases"].items()
    ]
    with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
        folder = Path(tmp)
        for i in range(0, len(batch), 160):
            render(batch[i : i + 160], folder)
        print(
            f"Verified {len(batch)} renders. Running SGEM with and without cell check.",
            flush=True,
        )
        with ProcessPoolExecutor(3) as pool:
            rows = list(pool.map(one, [(p, k, tex, folder) for p, k, tex, _ in batch], chunksize=4))
    out = Path("results/experiments/structure.csv")
    with out.open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "kind", "positive", "full0", "full"])
        writer.writerows(rows)
    print("Accepted          without cell    with cell")
    for group, subset in [
        ("valid", [r for r in rows if r[2]]),
        ("edited", [r for r in rows if not r[2]]),
        ("merge", [r for r in rows if r[1] == "merge"]),
    ]:
        print(
            f"{group:16}",
            *(f"{sum(r[i] for r in subset)}/{len(subset)}" for i in (3, 4)),
            sep="    ",
        )
    print(out)


if __name__ == "__main__":
    main()
