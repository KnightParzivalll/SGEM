"""Пересчитывает публичную галерею по включённым в репозиторий синтетическим примерам."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gallery import build


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "site")
    args = parser.parse_args()
    dataset = ROOT / "demo-inputs"
    entries = json.loads((dataset / "manifest.json").read_text())
    if not entries or any(r["group"] != "syn" or r.get("path") is not None for r in entries):
        raise ValueError("The public gallery requires synthetic examples")
    output = args.output.resolve() / "index.html"
    output.with_name("index_data").mkdir(parents=True, exist_ok=True)
    rows = [build.build_one((entry, output, False, dataset)) for entry in entries]
    build.write_index(rows, output, dataset)


if __name__ == "__main__":
    main()
