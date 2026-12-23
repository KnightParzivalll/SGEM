"""Пересобирает HTML по существующим проверенным записям с деталями."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gallery import build, records

for ds in sys.argv[1:]:
    assert ds in ("r20", "stress", "holdout")
    dataset = build.PROJECT / "data" / ds
    path = build.HERE / ("index.html" if ds == "r20" else ds + ".html")
    rows = records.index(path)
    L = json.loads((dataset / "manifest.json").read_text())
    for r, q in zip(rows, L, strict=True):
        assert r["id"] == q["id"]
        r["original_id"] = q.get("original_id", q["id"])
        r["source_image"] = build.image_data(dataset / q["source"])
    build.write_index(rows, path, dataset)
