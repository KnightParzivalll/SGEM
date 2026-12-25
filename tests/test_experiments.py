import hashlib
import io
import json
import zlib

import numpy as np
import pytest

from experiments import structure, visual
from sgem.cli import parser


def test_experiment_defaults():
    assert parser().parse_args(["experiments"]).suite == "all"
    cases = json.loads(structure.INDEX.read_text())
    assert len(cases) == 318
    assert sum(len(c["cases"]) for c in cases.values()) == 1320


def test_t3_does_not_split_ties():
    y = np.array([True, True, False, False])
    scores = np.array([0.95, 0.90, 0.90, 0.40])
    m, t3 = visual.report(scores, y)
    assert (m["tp"], m["fp"], t3) == (2, 1, 0.5)


@pytest.mark.parametrize("mode", [0, 8])
def test_range_download(tmp_path, monkeypatch, mode):
    monkeypatch.setattr(structure, "CACHE", tmp_path)
    monkeypatch.delenv("SGEM_UNIMER_IMAGES", raising=False)
    raw = b"example"
    chunk = zlib.compress(raw, wbits=-15) if mode else raw
    entry = {"offset": 14, "size": len(chunk), "sha": hashlib.sha256(raw).hexdigest(), "mode": mode}
    calls = []

    def serve(request, **kwargs):
        calls.append(request.get_header("Range"))
        response = io.BytesIO(chunk)
        response.status = 206
        response.headers = {"Content-Range": f"bytes 100-{99 + len(chunk)}/1983641138"}
        return response

    monkeypatch.setattr(structure, "urlopen", serve)
    for _ in range(2):
        assert structure.source(("1", entry)).read_bytes() == raw
    assert calls == [f"bytes=100-{99 + len(chunk)}"]
