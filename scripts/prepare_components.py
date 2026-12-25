# /// script
# requires-python = ">=3.12"
# dependencies = ["pyarrow==27.0.0", "numpy>=2.2,<3", "opencv-python-headless>=4.11,<5"]
# ///
import sys
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

output = Path(sys.argv[2])
output.mkdir(parents=True, exist_ok=True)
for name in sys.argv[3:]:
    p = Path(sys.argv[1]) / "data" / (name + ".parquet")
    t = pq.read_table(p)

    def images(k):
        return np.stack(
            [
                cv2.imdecode(np.frombuffer(v["bytes"], np.uint8), 0)
                for v in t[k].to_pylist()
            ]
        )

    if p.stem == "clean":
        np.savez(
            output / "clean",
            x=images("image"),
            y=t["y"].to_pylist(),
            src=t["src"].to_pylist(),
        )
    else:
        metadata = {}
        if name == "test":
            metadata["group"] = [s.rsplit(":", 1)[0] for s in t["anchor"].to_pylist()]
        if name == "blind":
            metadata["group"] = [str(i) for i in t["id"].to_pylist()]
            metadata["tokens"] = t["tokens"].to_pylist()
        np.savez(
            output / p.stem,
            x=np.stack([images("left"), images("right")], 1),
            y=np.array(t["y"].to_pylist(), bool),
            **metadata,
        )
    print(p.stem, len(t), str(t["y"][:3].to_pylist())[:70])
