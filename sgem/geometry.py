"""Пространственное и визуальное совмещение двух независимо построенных графов формул."""

from collections import Counter, defaultdict
from math import log
from statistics import median

RELATIONS = ("left_of", "above", "upper_right", "lower_right")


def _features(graph):
    parts = sorted(
        graph["components"], key=lambda c: (c["centroid"][0], c["centroid"][1])
    )
    if not parts:
        return []
    x0 = min(c["bbox"][0] for c in parts)
    y0 = min(c["bbox"][1] for c in parts)
    width = max(c["bbox"][2] for c in parts) - x0 or 1
    height = max(c["bbox"][3] for c in parts) - y0 or 1
    heights = sorted(c["height"] for c in parts)
    scale = heights[len(heights) // 2] or 1
    degrees = defaultdict(Counter)
    for edge in graph["relationships"]:
        if edge["type"] in RELATIONS:
            degrees[edge["from"]][edge["type"]] += 1
            degrees[edge["to"]][edge["type"]] += 1
    return [
        {
            "component": c,
            "x": (c["centroid"][0] - x0) / width,
            "y": (c["centroid"][1] - y0) / height,
            "w": c["width"] / scale,
            "h": c["height"] / scale,
            "degree": degrees[c["id"]],
        }
        for c in parts
    ]


def _cost(a, b):
    position = 1.1 * abs(a["x"] - b["x"]) + 0.45 * abs(a["y"] - b["y"])
    size = 0.10 * min(2, abs(log((a["w"] + 0.1) / (b["w"] + 0.1))))
    size += 0.10 * min(2, abs(log((a["h"] + 0.1) / (b["h"] + 0.1))))
    shape = 0.18 if a["component"]["shape_type"] != b["component"]["shape_type"] else 0
    degree = 0.025 * sum(abs(a["degree"][t] - b["degree"][t]) for t in RELATIONS)
    return position + size + shape + min(0.25, degree)


def _edge_index(graph):
    edges = defaultdict(set)
    for edge in graph["relationships"]:
        edges[edge["from"], edge["to"]].add(edge["type"])
    return edges


def _rows(graph):
    """Использует высокие разделители как опорные элементы строк, затем присоединяет к ним остальные знаки."""
    parts = graph["components"]
    if not parts:
        return []
    typical_height = median(c["height"] for c in parts)
    anchors = sorted(
        (c for c in parts if c["height"] >= 2.5 * typical_height),
        key=lambda c: c["centroid"][1],
    )
    groups = []
    for part in anchors:
        if not groups or (
            part["centroid"][1] - groups[-1][-1]["centroid"][1] > 2 * typical_height
            and part["bbox"][1] >= max(c["bbox"][3] for c in groups[-1])
        ):
            groups.append([part])
        else:
            groups[-1].append(part)
    # Высокая дробь или радикал сами по себе образуют одну строку.
    row_centers = (
        [sum(c["centroid"][1] for c in group) / len(group) for group in groups]
        if len(groups) > 1
        else [median(c["centroid"][1] for c in parts)]
    )
    rows = [
        {"index": i, "center_y": round(center, 2), "components": []}
        for i, center in enumerate(row_centers)
    ]
    for part in parts:
        closest = min(
            range(len(rows)), key=lambda i: abs(part["centroid"][1] - row_centers[i])
        )
        rows[closest]["components"].append(part)
    return [row for row in rows if row["components"]]


def _row_graph(graph, row):
    ids = {part["id"] for part in row["components"]}
    return {
        "components": row["components"],
        "relationships": [
            edge
            for edge in graph["relationships"]
            if edge["from"] in ids and edge["to"] in ids
        ],
    }
