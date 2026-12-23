"""Согласование строк, проверка покрытия и сохранности направленных связей."""

from statistics import median

from .assignment import _align_units
from .geometry import _edge_index, _row_graph, _rows


def match_spatial_graphs(source, render, shape_distance=None):
    """Сначала сопоставляет строки, затем строит уникальные пары компонент внутри них."""
    source_rows, render_rows = _rows(source), _rows(render)
    fallback = len(source["components"]) == len(render["components"]) and [
        len(r["components"]) for r in source_rows
    ] != [len(r["components"]) for r in render_rows]
    if fallback:
        source_rows, render_rows = (
            [
                dict(
                    index=0,
                    center_y=median(c["centroid"][1] for c in g["components"]),
                    components=g["components"],
                )
            ]
            for g in (source, render)
        )

    def align_rows(distance):
        pairs, total_cost = [], 0.0
        for left_row, right_row in zip(source_rows, render_rows):
            row_pairs, cost = _align_units(
                _row_graph(source, left_row), _row_graph(render, right_row), distance
            )
            pairs.extend(row_pairs)
            total_cost += cost
        if len(source_rows) != len(render_rows):
            total_cost += 0.57 * sum(
                len(row["components"])
                for row in (
                    source_rows[len(render_rows) :] + render_rows[len(source_rows) :]
                )
            )
        return pairs, total_cost

    baseline_pairs, baseline_cost = align_rows(None)
    pairs, total_cost = (
        align_rows(shape_distance)
        if shape_distance
        else (baseline_pairs, baseline_cost)
    )
    source_edges, render_edges = _edge_index(source), _edge_index(render)

    def relation_agreement(assignments):
        mapping = {p["source_id"]: p["render_id"] for p in assignments}
        consistent, checked = 0, 0
        for (left, right), types in source_edges.items():
            if left in mapping and right in mapping:
                checked += len(types)
                consistent += len(types & render_edges[mapping[left], mapping[right]])
        return consistent, checked

    baseline_mapping = {p["source_id"]: p["render_id"] for p in baseline_pairs}
    proposed_mapping = {p["source_id"]: p["render_id"] for p in pairs}
    changed = sum(
        proposed_mapping.get(sid) != rid for sid, rid in baseline_mapping.items()
    )
    if changed:
        baseline_consistent, baseline_checked = relation_agreement(baseline_pairs)
        proposed_consistent, proposed_checked = relation_agreement(pairs)
        baseline_agreement = (
            baseline_consistent / baseline_checked if baseline_checked else 1.0
        )
        proposed_agreement = (
            proposed_consistent / proposed_checked if proposed_checked else 1.0
        )
        if (
            total_cost > baseline_cost + 0.03 * changed
            or proposed_agreement < baseline_agreement
        ):
            pairs, total_cost = baseline_pairs, baseline_cost
    mapping = {p["source_id"]: p["render_id"] for p in pairs}
    consistent, checked = relation_agreement(pairs)
    matched_source = {p["source_id"] for p in pairs}
    matched_render = {p["render_id"] for p in pairs}
    n, m = len(source["components"]), len(render["components"])
    coverage_complete = bool(n and n == m and len(pairs) == n)
    agreement = consistent / checked if checked else None
    geometry_consistent = agreement is None or agreement >= 0.65
    return {
        "row_fallback": fallback,
        "pairs": pairs,
        "success": coverage_complete and geometry_consistent,
        "baseline_pairs": baseline_pairs if shape_distance else [],
        "shape_changed_sources": [
            sid
            for sid in sorted(set(baseline_mapping) | set(mapping))
            if baseline_mapping.get(sid) != mapping.get(sid)
        ],
        "coverage_complete": coverage_complete,
        "geometry_consistent": geometry_consistent,
        "source_rows": [
            {
                "index": row["index"],
                "center_y": row["center_y"],
                "component_ids": [c["id"] for c in row["components"]],
            }
            for row in source_rows
        ],
        "render_rows": [
            {
                "index": row["index"],
                "center_y": row["center_y"],
                "component_ids": [c["id"] for c in row["components"]],
            }
            for row in render_rows
        ],
        "source_coverage": round(len(pairs) / n, 3) if n else 0.0,
        "render_coverage": round(len(pairs) / m, 3) if m else 0.0,
        "unmatched_source": [
            c["id"] for c in source["components"] if c["id"] not in matched_source
        ],
        "unmatched_render": [
            c["id"] for c in render["components"] if c["id"] not in matched_render
        ],
        "relation_agreement": round(agreement, 3) if agreement is not None else None,
        "relations_checked": checked,
        "relations_preserved": consistent,
        "alignment_cost": round(total_cost, 3),
    }
