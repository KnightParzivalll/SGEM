"""Назначение внутри строки и уточнение по связям и визуальным признакам."""

from collections import defaultdict

from .geometry import _cost, _features


def _assignment(costs):
    """Прямоугольное назначение один к одному с минимальной стоимостью, где строк не больше, чем столбцов."""
    n, m = len(costs), len(costs[0]) if costs else 0
    if not n:
        return []
    u, v, matched, previous = (
        [0.0] * (n + 1),
        [0.0] * (m + 1),
        [0] * (m + 1),
        [0] * (m + 1),
    )
    for i in range(1, n + 1):
        matched[0] = i
        column = 0
        minimum = [float("inf")] * (m + 1)
        used = [False] * (m + 1)
        while True:
            used[column] = True
            row = matched[column]
            delta, next_column = float("inf"), 0
            for j in range(1, m + 1):
                if used[j]:
                    continue
                value = costs[row - 1][j - 1] - u[row] - v[j]
                if value < minimum[j]:
                    minimum[j], previous[j] = value, column
                if minimum[j] < delta:
                    delta, next_column = minimum[j], j
            for j in range(m + 1):
                if used[j]:
                    u[matched[j]] += delta
                    v[j] -= delta
                else:
                    minimum[j] -= delta
            column = next_column
            if matched[column] == 0:
                break
        while True:
            next_column = previous[column]
            matched[column] = matched[next_column]
            column = next_column
            if column == 0:
                break
    return [(matched[j] - 1, j - 1) for j in range(1, m + 1) if matched[j]]


def _incident(graph):
    edges = defaultdict(set)
    for edge in graph["relationships"]:
        i, j, label = edge["from"], edge["to"], edge["type"]
        edges[i, j].add((0, label))
        edges[j, i].add((1, label))
    return edges


def _visual_penalties(a, b, base, positions, shape_distance):
    m = len(b)
    shape_penalties = [[0.0] * m for _ in a]
    selected = dict(positions)
    if hasattr(shape_distance, "batch"):
        shape_distance.batch(
            [
                (a[i]["component"]["id"], b[j]["component"]["id"])
                for i, k in positions
                for j in range(m)
                if base[i][j] <= base[i][k] + 0.05
            ]
        )
    for i, left in enumerate(a):
        if i not in selected:
            continue
        # Форма помогает выбрать между геометрически близкими вариантами,
        # но не добавляет кандидатов вдали от найденного геометрического назначения.
        nearby = [j for j in range(m) if base[i][j] <= base[i][selected[i]] + 0.05]
        distances = {}
        for j in nearby:
            value = shape_distance(left["component"]["id"], b[j]["component"]["id"])
            if value is not None:
                distances[j] = value
        if len(distances) < 2:
            continue
        ordered = sorted(distances.values())
        best = ordered[0]
        reference = ordered[len(ordered) // 2]
        if reference - best < 0.005:
            continue
        scale = max(reference - best, 0.01)
        for j, value in distances.items():
            shape_penalties[i][j] = 0.04 * min(1.0, (value - best) / scale)
    return shape_penalties


def _align_units(source, render, shape_distance=None):
    a, b = _features(source), _features(render)
    n, m = len(a), len(b)
    if not n or not m:
        return [], 0.57 * max(n, m)
    base = [[_cost(left, right) for right in b] for left in a]

    def solve(costs):
        if n <= m:
            return _assignment(costs)
        return [
            (j, i) for i, j in _assignment([list(column) for column in zip(*costs)])
        ]

    source_edges, render_edges = _incident(source), _incident(render)
    source_by_id = {item["component"]["id"]: item for item in a}
    nearest = {}
    for left in a:
        cid = left["component"]["id"]
        nearest[cid] = sorted(
            (other["component"]["id"] for other in a if other is not left),
            key=lambda other: (
                abs(source_by_id[other]["x"] - left["x"])
                + abs(source_by_id[other]["y"] - left["y"])
            ),
        )[:4]

    def solve_with_relations(costs):
        positions = solve(costs)
        for _ in range(2):
            mapped = {
                a[i]["component"]["id"]: b[j]["component"]["id"] for i, j in positions
            }
            refined = []
            for i, left in enumerate(a):
                lid = left["component"]["id"]
                row = []
                for j, right in enumerate(b):
                    rid = right["component"]["id"]
                    comparisons = []
                    for neighbor in nearest[lid]:
                        if neighbor not in mapped or neighbor == lid:
                            continue
                        target = mapped[neighbor]
                        if target == rid:
                            continue
                        original = source_edges[lid, neighbor]
                        proposed = render_edges[rid, target]
                        if original:
                            comparisons.append(len(original & proposed) / len(original))
                    penalty = (
                        0.25 * (1 - sum(comparisons) / len(comparisons))
                        if comparisons
                        else 0
                    )
                    row.append(costs[i][j] + penalty)
                refined.append(row)
            updated = solve(refined)
            if set(updated) == set(positions):
                break
            positions = updated
        return positions

    positions = solve_with_relations(base)
    shape_penalties = [[0.0] * m for _ in range(n)]
    if shape_distance:
        shape_penalties = _visual_penalties(a, b, base, positions, shape_distance)
        augmented = [
            [base[i][j] + shape_penalties[i][j] for j in range(m)] for i in range(n)
        ]
        positions = solve_with_relations(augmented)
    pairs = []
    for i, j in sorted(positions, key=lambda pair: a[pair[0]]["x"]):
        left, right = a[i], b[j]
        cost = base[i][j]
        pairs.append(
            {
                "source_id": left["component"]["id"],
                "render_id": right["component"]["id"],
                "cost": round(cost, 3),
                "shape_penalty": round(shape_penalties[i][j], 4),
                "confidence": round(max(0.0, 1.0 - cost / 1.14), 3),
            }
        )
    return pairs, sum(base[i][j] for i, j in positions) + 0.57 * abs(n - m)
