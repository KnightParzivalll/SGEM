"""Оценка направленных структурных отношений SGEM после успешного совмещения исходника с рендером."""

import numpy as np


def score(d, t=0.32):
    a = d["angle"] / 1.14
    b = d["baseline"] / t
    # Ослабляем штраф за сдвиг к базовой линии при слабых угловых признаках.
    role = b * min(1, 0.68 + 0.50 * d["angle"])
    terms = dict(
        inversion=d["rev"] / 0.16,
        baseline=role,
        order=d["order"] / 1.35,
        column=d["column"],
        cell=d["cell"] / 0.92,
        angle=a,
    )
    key = max(terms, key=terms.get)
    return terms, key


def structural(source_graph, render_graph, pairs):
    if not pairs:
        raise ValueError("A nonempty alignment is required")

    def vectors(graph, field):
        boxes = {c["id"]: c["bbox"] for c in graph["components"]}
        keys = [p[field] for p in pairs]
        if len(set(keys)) != len(keys) or set(keys) != set(boxes):
            raise ValueError("Expected complete bijection")
        bb = np.asarray([boxes[k] for k in keys], dtype=float)
        h = (bb[:, 2:] - bb[:, :2]).max(1)
        if min(h) <= 0:
            raise ValueError("Invalid component size")
        c = (bb[:, :2] + bb[:, 2:]) / 2
        return (
            (c[:, None] - c[None, :]) / np.maximum(h[:, None], h[None, :])[:, :, None]
        ).T

    x, y = vectors(source_graph, "source_id")
    u, v = vectors(render_graph, "render_id")
    clip = lambda t: np.clip(t, 0, 1)
    lo = np.minimum(x, u)
    hi = np.maximum(x, u)
    ly = np.minimum(abs(y), abs(v))
    hy = np.maximum(abs(y), abs(v))
    side = clip((lo - 0.05) / 0.12) * clip((1.85 - hi) / 0.35)
    peaks = {}

    def peak(name, values):
        peaks[name] = [int(i) for i in np.unravel_index(values.argmax(), values.shape)]
        return values.max()

    order = peak(
        "order", (clip((1.14 - hy) / 0.32) * np.maximum(0, np.minimum(x, -u)) / 0.30)
    )
    column = peak(
        "column",
        (
            clip((0.85 - np.maximum(abs(x), abs(u))) / 0.55)
            * np.maximum(0, np.minimum(y, -v))
            / 0.65
        ),
    )
    angle = peak(
        "angle",
        (
            abs(np.arctan2(y, x) - np.arctan2(v, u))
            * clip(lo / 0.25)
            * clip((2 - hi) / 0.55)
        ),
    )
    cross = peak("cross", (clip((1.15 - hy) / 0.4) * np.maximum(0, np.minimum(x, -u))))
    # Столбец подтверждает выровненный сосед в другой строке.
    support = (
        clip((0.70 - abs(x)) / 0.45)
        * clip((abs(y) - 1.12) / 0.5)
        * clip((4.8 - abs(y)) / 1.4)
    ).max(1)
    aligned = np.maximum(support[:, None], support[None, :])
    cell = peak(
        "cell",
        (
            clip((0.52 - hy) / 0.27)
            * clip(u / 0.45)
            * clip((1.62 - u) / 0.4)
            * np.maximum(0, x - u)
            * aligned
        ),
    )
    # Индекс, перенесённый на строку, должен исходить из области рядом с основанием.
    zone = side * clip((1.02 - hy) / 0.32) * clip((0.33 - ly) / 0.14)
    baseline = peak("baseline", (zone * abs(y - v)))
    rev = peak("rev", (side * clip((1.12 - hy) / 0.35) * np.where(y * v < 0, ly, 0)))
    terms, reason = score(
        dict(
            angle=max(angle, cross) / 0.67,
            order=order,
            column=column,
            cell=cell,
            baseline=baseline,
            rev=rev,
        )
    )
    D = terms[reason]
    feature = {"inversion": "rev", "angle": "cross" if cross > angle else "angle"}.get(
        reason, reason
    )
    return dict(
        indices=peaks[feature] if D else [],
        evidence={k: float(v) for k, v in terms.items()},
        similarity=float(0.88 ** (D**2)),
        severity=float(D),
        reason=("order" if feature == "cross" else reason) if D else None,
    )
