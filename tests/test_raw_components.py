from PIL import Image, ImageDraw

from sgem.images import raw_graph


def test_graph_keeps_disconnected_equal_bars_separate(tmp_path):
    image = Image.new("RGB", (70, 40), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((20, 12, 40, 13), fill="black")
    draw.rectangle((20, 22, 40, 23), fill="black")
    path = tmp_path / "equals.png"
    image.save(path)

    graph = raw_graph(path)
    assert len(graph["components"]) == 2
    assert graph["symbol_candidates"] == []
    assert all(
        "source_component_ids" not in part and "group_kind" not in part
        for part in graph["components"]
    )
