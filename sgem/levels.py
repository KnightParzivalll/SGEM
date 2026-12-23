"""Оценивает локальные уровни записи по компонентам изображения."""

from statistics import median
from typing import Any, Dict, List


def analyze_writing_levels(
    components: List[Dict[str, Any]],
) -> Dict[int, Dict[str, Any]]:
    """Находит ближайшую основную строку для каждой компоненты с учётом области дроби.

    Это геометрические гипотезы. Короткая строка или связный символ могут
    допускать разные трактовки, поэтому следующие этапы сохраняют исходные компоненты.
    """
    if not components:
        return {}
    glyphs = [
        c for c in components if c.get("shape_type") not in ("horizontal_line", "dot")
    ]
    glyphs = glyphs or components
    typical_height = float(median(c["height"] for c in glyphs))
    typical_width = float(median(c["width"] for c in glyphs))
    bars = [
        c
        for c in components
        if c.get("shape_type") == "horizontal_line"
        and c["width"] >= 1.8 * typical_width
    ]

    def region(component):
        cx, cy = component["centroid"]
        relevant = [
            bar
            for bar in bars
            if bar["id"] != component["id"]
            and bar["bbox"][0] <= cx <= bar["bbox"][2]
            and abs(cy - bar["centroid"][1]) <= 3 * typical_height
        ]
        if not relevant:
            return "main"
        bar = min(relevant, key=lambda b: abs(cy - b["centroid"][1]))
        return f"{bar['id']}:{'upper' if cy < bar['centroid'][1] else 'lower'}"

    regions = {c["id"]: region(c) for c in components}
    region_baselines = {
        name: float(
            median(c["centroid"][1] for c in glyphs if regions[c["id"]] == name)
        )
        for name in set(regions.values())
        if any(regions[c["id"]] == name for c in glyphs)
    }
    result = {}
    for component in components:
        cx, cy = component["centroid"]
        nearby = [
            other
            for other in glyphs
            if regions[other["id"]] == regions[component["id"]]
            and abs(other["centroid"][0] - cx) <= 4 * typical_width
        ]
        if not nearby:
            nearby = [component]
        rows = []
        for other in sorted(nearby, key=lambda c: c["centroid"][1]):
            if (
                not rows
                or other["centroid"][1] - rows[-1][-1]["centroid"][1]
                > 0.35 * typical_height
            ):
                rows.append([])
            rows[-1].append(other)
        global_baseline = region_baselines.get(regions[component["id"]], cy)
        row = max(
            rows,
            key=lambda group: (
                len(group)
                + (
                    1.25
                    if abs(median(c["centroid"][1] for c in group) - global_baseline)
                    <= 0.35 * typical_height
                    else 0
                ),
                sum(min(c["width"], 2 * typical_width) for c in group),
            ),
        )
        baseline = float(median(c["centroid"][1] for c in row))
        offset = cy - baseline
        level = (
            "upper"
            if offset < -0.35 * typical_height
            else "lower"
            if offset > 0.35 * typical_height
            else "baseline"
        )
        result[component["id"]] = {
            "region": regions[component["id"]],
            "baseline_y": baseline,
            "level": level,
            "offset_y": float(offset),
            "row_support": len(row),
            "typical_height": typical_height,
        }
    return result
