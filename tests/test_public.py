import json
import os
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from sgem import compare


def test_missing_graph(tmp_path):
    p = tmp_path / "empty.png"
    Image.new("L", (90, 30), 255).save(p)
    result = compare(p, p)
    assert not result.accepted and result.similarity is None


@pytest.mark.skipif(
    not os.getenv("SGEM_MSN_PATH")
    and not Path(".cache/resources/SGEM-MSN/SGEM-MSN.pt").is_file(),
    reason="Нужен SGEM-MSN.pt",
)
def test_pair(tmp_path):
    image = Image.new("L", (90, 36), 255)
    draw = ImageDraw.Draw(image)
    for x in [14, 47]:
        draw.rectangle((x, 6, x + 6, 30), fill=0)
    p = tmp_path / "two.png"
    image.save(p)
    result = compare(p, p)
    assert result.graph_matched and len(result.pairs) == 2
    assert result.structural == 1
    json.dumps(result.to_dict(), allow_nan=False)
