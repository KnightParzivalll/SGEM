# /// script
# requires-python = ">=3.12"
# dependencies = ["pyarrow==27.0.0"]
# ///
"""Восстановить замороженную выборку SGEM из локального репозитория Parquet."""

import json
import sys
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq


def restore(repo):
    dataset = {
        "SGEM-2000-R20": "r20",
        "SGEM-Holdout": "holdout",
        "SGEM-Stress": "stress",
    }[repo.name]
    data = Path(__file__).resolve().parents[1] / "data"
    data.mkdir(exist_ok=True)
    target = data / dataset
    if target.exists():
        raise FileExistsError(target)
    with TemporaryDirectory(dir=data) as tmp:
        root = Path(tmp) / dataset
        root.mkdir()
        for name in ("manifest.json", "frozen.sha256", "excluded.csv"):
            if (repo / "metadata" / name).exists():
                (root / name).write_bytes((repo / "metadata" / name).read_bytes())
        for name in ("README.md", "NOTICE", "LICENSE", "SOURCES.md"):
            (root / name).write_bytes((repo / name).read_bytes())
        records = json.loads((root / "manifest.json").read_text())
        rows = pq.read_table(repo / "data/test.parquet").to_pylist()
        for r, q in zip(records, rows, strict=True):
            if r["id"] != q["id"] or not r["id"].isascii() or not r["id"].isalnum():
                raise ValueError("ID")
            for key in ("source", "candidate", "control"):
                path = Path(r[key])
                if (
                    path.parent
                    not in (Path("source"), Path("candidate"), Path("reference"))
                    or path.name != r["id"] + ".png"
                    or str(path) != q[key]["path"]
                ):
                    raise ValueError(path)
                (root / path.parent).mkdir(exist_ok=True)
                (root / path).write_bytes(q[key]["bytes"])
        for line in (root / "frozen.sha256").read_text().splitlines():
            digest, name = line.split("  ", 1)
            if (
                not (root / name).resolve().is_relative_to(root.resolve())
                or sha256((root / name).read_bytes()).hexdigest() != digest
            ):
                raise ValueError(name)
        root.rename(target)
    print(target, len(rows))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("uv run scripts/restore_benchmark.py PATH_TO_DATASET ...")
    for arg in sys.argv[1:]:
        restore(Path(arg))
