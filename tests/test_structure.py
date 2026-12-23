import pytest

from sgem.scoring import assess_formula
from sgem.structure import structural


def graph(y):
    return {
        "components": [
            {"id": 0, "bbox": [0, 10, 10, 20]},
            {"id": 1, "bbox": [10, y, 20, y + 10]},
        ]
    }


def test_spatial_conflict():
    pairs = [dict(source_id=i, render_id=i) for i in [0, 1]]
    same = structural(graph(4), graph(4), pairs)
    assert same["similarity"] == 1 and not same["indices"]
    flip = structural(graph(4), graph(16), pairs)
    assert flip["similarity"] < 0.88 and set(flip["indices"]) == {0, 1}
    with pytest.raises(ValueError):
        structural(graph(4), graph(16), pairs[:1])


@pytest.mark.parametrize(
    "v,s,status",
    [
        (0.95, 0.87, "review_structure"),
        (0.87, 0.98, "review_glyph"),
        (0.88, 0.88, "accepted"),
        (0.7, 0.5, "review_both"),
    ],
)
def test_final_score(v, s, status):
    m = {"success": True, "structure": {"similarity": s}}
    a = assess_formula(m, {"pairs": [{"score": v}]})
    assert a["visual_similarity"] == v and a["structural_similarity"] == s
    assert a["similarity"] == min(v, s) and a["status"] == status
    assert a["accepted"] == (status == "accepted")
