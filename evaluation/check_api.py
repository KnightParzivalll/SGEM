"""Сверка публичного API с сохранёнными решениями, баллами и парами."""

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gallery.build import validate_dataset
from gallery.records import detail
from sgem import compare


def verify(dataset):
    root = ROOT / "data" / dataset
    page = ROOT / "gallery" / ("index.html" if dataset == "r20" else dataset + ".html")
    validate_dataset(root)
    rows = json.loads((root / "manifest.json").read_text())
    for row in rows:
        result = compare(
            root / row["source"], root / row["candidate"], latex=row["latex"]
        )
        saved = detail(page, row["id"])["matching"]
        a = saved["assessment"]
        scores = [
            (result.visual, a["visual_similarity"]),
            (result.structural, a["structural_similarity"]),
            (result.similarity, a["similarity"]),
        ]
        pairs = [(p.source_id, p.render_id) for p in result.pairs]
        expected = [(p["source_id"], p["render_id"]) for p in saved["pairs"]]
        if (
            result.status != saved["final_status"]
            or result.accepted != saved["final_accepted"]
            or pairs != expected
            or any(
                x != y
                and (x is None or y is None or not math.isclose(x, y, abs_tol=1e-6))
                for x, y in scores
            )
        ):
            raise ValueError(f"{dataset}/{row['id']}: расхождение с галереей")
    print(dataset, len(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["r20", "holdout", "stress"])
    args = parser.parse_args()
    for name in [args.dataset] if args.dataset else ["r20", "holdout", "stress"]:
        verify(name)
