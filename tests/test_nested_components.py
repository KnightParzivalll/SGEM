from sgem.images import merge_nested_components


def component(cid, bbox, area):
    x0, y0, x1, y1 = bbox
    return {
        "id": cid,
        "bbox": bbox,
        "area": area,
        "width": x1 - x0,
        "height": y1 - y0,
        "centroid": ((x0 + x1) / 2, (y0 + y1) / 2),
        "shape_type": "blob",
    }


def test_tiny_nested_fragment_becomes_one_unit_without_changing_raw_graph():
    parts = [
        component(0, [0, 0, 8, 8], 18),
        component(1, [3, 3, 5, 5], 5),
        component(2, [12, 0, 20, 8], 18),
    ]
    raw = {"components": parts, "relationships": [], "image_shape": (24, 24)}
    merged, groups = merge_nested_components(raw)
    assert [part["id"] for part in raw["components"]] == [0, 1, 2]
    assert [part["id"] for part in merged["components"]] == [0, 2]
    assert merged["components"][0]["area"] == 23
    assert merged["components"][0]["bbox"] == [0, 0, 8, 8]
    assert merged["components"][0]["source_component_ids"] == [0, 1]
    assert groups[0]["child_ids"] == [1]


def test_large_enclosed_component_is_kept_separate():
    parts = [
        component(0, [0, 0, 10, 10], 20),
        component(1, [3, 3, 7, 7], 10),
        component(2, [14, 0, 24, 10], 20),
    ]
    merged, groups = merge_nested_components({"components": parts})
    assert len(merged["components"]) == 3
    assert groups == []
