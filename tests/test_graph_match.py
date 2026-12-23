from sgem.geometry import _rows
from sgem.matching import match_spatial_graphs


def graph(offset, extra=False):
    parts = []
    for i, x in enumerate((0, 15, 30) if extra else (0, 30)):
        parts.append(
            {
                "id": i,
                "bbox": [x + offset, 0, x + offset + 5, 10],
                "centroid": [x + offset + 2.5, 5],
                "width": 5,
                "height": 10,
                "shape_type": "blob",
            }
        )
    return {
        "components": parts,
        "relationships": [
            {"from": parts[0]["id"], "to": parts[-1]["id"], "type": "left_of"}
        ],
    }


def test_matches_two_translated_spatial_graphs():
    result = match_spatial_graphs(graph(0), graph(100))
    assert [(p["source_id"], p["render_id"]) for p in result["pairs"]] == [
        (0, 0),
        (1, 1),
    ]
    assert result["relation_agreement"] == 1.0
    assert result["unmatched_source"] == result["unmatched_render"] == []
    assert result["success"] is True
    assert result["source_coverage"] == result["render_coverage"] == 1.0


def test_reports_extra_render_component():
    result = match_spatial_graphs(graph(0), graph(100, extra=True))
    assert len(result["pairs"]) == 2
    assert len(result["unmatched_render"]) == 1
    assert result["success"] is False
    assert result["source_coverage"] == 1.0
    assert result["render_coverage"] < 1.0


def test_equal_counts_force_unique_complete_assignment_even_with_poor_geometry():
    source = graph(0)
    render = graph(100)
    render["components"][1]["bbox"] = [200, 200, 220, 230]
    render["components"][1]["centroid"] = [210, 215]
    result = match_spatial_graphs(source, render)
    assert result["success"] is True
    assert len(result["pairs"]) == 2
    assert len({pair["source_id"] for pair in result["pairs"]}) == 2
    assert len({pair["render_id"] for pair in result["pairs"]}) == 2


def test_multiline_formula_matches_within_rows():
    def multiline(offset, id_offset):
        components = []
        relationships = []
        for row, y in enumerate((0, 90, 180)):
            for column, x in enumerate((0, 30, 60, 90)):
                identifier = id_offset + row * 4 + column
                tall = column == 0
                height = 60 if tall else 12
                components.append(
                    {
                        "id": identifier,
                        "bbox": [x + offset, y, x + offset + 8, y + height],
                        "centroid": [x + offset + 4, y + height / 2],
                        "width": 8,
                        "height": height,
                        "shape_type": "blob",
                    }
                )
            relationships.append(
                {
                    "from": id_offset + row * 4,
                    "to": id_offset + row * 4 + 1,
                    "type": "left_of",
                }
            )
        return {"components": components, "relationships": relationships}

    result = match_spatial_graphs(multiline(0, 0), multiline(100, 10))
    assert [len(row["component_ids"]) for row in result["source_rows"]] == [4, 4, 4]
    assert {(p["source_id"], p["render_id"]) for p in result["pairs"]} == {
        (i, i + 10) for i in range(12)
    }
    assert result["success"] is True


def test_full_coverage_does_not_override_disagreeing_relations():
    source, render = graph(0), graph(100)
    render["relationships"][0]["type"] = "above"
    result = match_spatial_graphs(source, render)
    assert result["coverage_complete"] is True
    assert result["geometry_consistent"] is False
    assert result["success"] is False


def test_overlapping_tall_fraction_parts_do_not_create_extra_rows():
    components = []
    for i, (y, height) in enumerate(
        ((0, 80), (55, 60), (20, 12), (35, 12), (72, 12), (90, 12))
    ):
        components.append(
            {
                "id": i,
                "bbox": [i * 20, y, i * 20 + 8, y + height],
                "centroid": [i * 20 + 4, y + height / 2],
                "width": 8,
                "height": height,
                "shape_type": "blob",
            }
        )
    assert len(_rows({"components": components})) == 1
