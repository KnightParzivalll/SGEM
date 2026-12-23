import math

from sgem.geometry import _cost, _features, _row_graph, _rows
from sgem.msn import PairCache


def candidate_options(source_graph, render_graph, matching, relative_threshold=0.85):
    """Диагностика галереи: сравнение геометрических стоимостей внутри сопоставленных строк."""
    selected = {pair["source_id"]: pair["render_id"] for pair in matching["pairs"]}
    options = []
    source_rows, render_rows = _rows(source_graph), _rows(render_graph)
    if matching["row_fallback"]:
        source_rows, render_rows = [source_graph], [render_graph]
    for source_row, render_row in zip(source_rows, render_rows):
        source_features = _features(_row_graph(source_graph, source_row))
        render_features = _features(_row_graph(render_graph, render_row))
        for source in source_features:
            source_id = source["component"]["id"]
            costs = sorted(
                (
                    (render["component"]["id"], _cost(source, render))
                    for render in render_features
                ),
                key=lambda item: item[1],
            )
            if not costs:
                continue
            best_cost = costs[0][1]
            candidates = []
            similar_total = 0
            for render_id, cost in costs:
                relative = math.exp(best_cost - cost)
                chosen = selected.get(source_id) == render_id
                similar = relative >= relative_threshold
                similar_total += similar
                if (similar and similar_total <= 8) or chosen:
                    candidates.append(
                        {
                            "render_id": render_id,
                            "cost": round(cost, 3),
                            "relative_score": round(100 * relative, 1),
                            "selected": chosen,
                        }
                    )
            options.append(
                {
                    "source_id": source_id,
                    "selected_render_id": selected.get(source_id),
                    "candidates": candidates,
                    "similar_total": similar_total,
                }
            )
    covered = {option["source_id"] for option in options}
    for component in source_graph["components"]:
        if component["id"] not in covered:
            options.append(
                {
                    "source_id": component["id"],
                    "selected_render_id": None,
                    "candidates": [],
                    "similar_total": 0,
                }
            )
    return sorted(options, key=lambda option: option["source_id"])


def score_candidate_options(options, source_images, render_images):
    cache = PairCache(source_images, render_images, "SGEM-MSN")
    cache.batch(
        [(o["source_id"], c["render_id"]) for o in options for c in o["candidates"]]
    )
    for o in options:
        for c in o["candidates"]:
            c["glyph_score"] = cache.scores[o["source_id"], c["render_id"]]
