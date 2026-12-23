"""Вычисляет пространственные отношения между компонентами изображения.

Учитывает положения слева, справа, сверху и снизу, выравнивание, близость и другие отношения.
"""

from typing import Any, Dict, List

import numpy as np

from .levels import analyze_writing_levels


def compute_spatial_relationships(
    components: List[Dict[str, Any]], levels: Dict[int, Dict[str, Any]] = None
) -> List[Dict[str, Any]]:
    """Вычисляет пространственные отношения для всех пар компонент.

    Возвращает список словарей с полями from и to для идентификаторов компонент,
    type для типа отношения и distance для пространственного расстояния, смысл которого зависит от отношения.
    """
    if not components:
        return []

    relationships = []
    levels = levels if levels is not None else analyze_writing_levels(components)

    for i, comp_a in enumerate(components):
        for j, comp_b in enumerate(components):
            if i >= j:
                continue

            # Извлечение сведений о компоненте
            a_bbox = comp_a["bbox"]  # [x0, y0, x1, y1]
            b_bbox = comp_b["bbox"]
            a_cx, a_cy = comp_a["centroid"]
            b_cx, b_cy = comp_b["centroid"]

            # Проверка пространственных отношений
            rels = _compute_pair_relationships(
                a_bbox,
                b_bbox,
                (a_cx, a_cy),
                (b_cx, b_cy),
                comp_a["id"],
                comp_b["id"],
                0.3 * min(comp_a["height"], comp_b["height"]),
                0.3 * min(comp_a["width"], comp_b["width"]),
                2.0 * max(comp_a["width"], comp_b["width"]),
                levels[comp_a["id"]],
                levels[comp_b["id"]],
            )

            relationships.extend(rels)

    return relationships


def _compute_pair_relationships(
    a_bbox: List[int],
    b_bbox: List[int],
    a_centroid: tuple,
    b_centroid: tuple,
    a_id: int,
    b_id: int,
    h_align_threshold: float,
    v_align_threshold: float,
    near_threshold: float,
    a_level: Dict[str, Any],
    b_level: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Вычисляет пространственные отношения между двумя компонентами."""
    relationships = []

    a_x0, a_y0, a_x1, a_y1 = a_bbox
    b_x0, b_y0, b_x1, b_y1 = b_bbox
    a_cx, a_cy = a_centroid
    b_cx, b_cy = b_centroid

    # Вычисление перекрытий
    h_overlap = _overlap_1d(a_y0, a_y1, b_y0, b_y1)
    v_overlap = _overlap_1d(a_x0, a_x1, b_x0, b_x1)

    # Выравнивание по горизонтали при близких координатах y
    y_diff = abs(a_cy - b_cy)
    if y_diff < h_align_threshold:
        relationships.append(
            {
                "from": a_id,
                "to": b_id,
                "type": "aligned_horizontally",
                "distance": float(y_diff),
            }
        )

    # Выравнивание по вертикали при близких координатах x
    x_diff = abs(a_cx - b_cx)
    if x_diff < v_align_threshold:
        relationships.append(
            {
                "from": a_id,
                "to": b_id,
                "type": "aligned_vertically",
                "distance": float(x_diff),
            }
        )

    # Отношения слева и справа требуют перекрытия по вертикали
    if h_overlap > 0.3:
        if a_x1 <= b_x0:
            # A слева от B
            distance = b_x0 - a_x1
            relationships.append(
                {
                    "from": a_id,
                    "to": b_id,
                    "type": "left_of",
                    "distance": float(distance),
                }
            )
        elif b_x1 <= a_x0:
            # B слева от A, добавляем обратное отношение
            distance = a_x0 - b_x1
            relationships.append(
                {
                    "from": b_id,
                    "to": a_id,
                    "type": "left_of",
                    "distance": float(distance),
                }
            )

    # Отношения сверху и снизу требуют перекрытия по горизонтали
    if v_overlap > 0.3:
        if a_y1 <= b_y0:
            # A выше B
            distance = b_y0 - a_y1
            relationships.append(
                {"from": a_id, "to": b_id, "type": "above", "distance": float(distance)}
            )
        elif b_y1 <= a_y0:
            distance = a_y0 - b_y1
            relationships.append(
                {"from": b_id, "to": a_id, "type": "above", "distance": float(distance)}
            )

    # Диагональное положение индекса не требует перекрытия рамок.
    script_dx = b_cx - a_cx
    local_width = max(a_x1 - a_x0, b_x1 - b_x0)
    local_height = max(a_y1 - a_y0, b_y1 - b_y0)
    if script_dx >= 0:
        source_id, target_id = a_id, b_id
        source_y, target_y = a_cy, b_cy
        source_level, target_level = a_level, b_level
        dx = script_dx
    else:
        source_id, target_id = b_id, a_id
        source_y, target_y = b_cy, a_cy
        source_level, target_level = b_level, a_level
        dx = -script_dx
    dy = target_y - source_y
    if (
        0 < dx <= 1.5 * local_width
        and 0.2 * local_height < abs(dy) <= 1.5 * local_height
        and source_level["region"] == target_level["region"]
        and source_level["level"] == "baseline"
    ):
        baseline = source_level["baseline_y"]
        direction = "upper" if dy < 0 else "lower"
        if (
            direction == "upper"
            and target_y < baseline - 0.35 * source_level["typical_height"]
        ) or (
            direction == "lower"
            and target_y > baseline + 0.35 * source_level["typical_height"]
        ):
            relationships.append(
                {
                    "from": source_id,
                    "to": target_id,
                    "type": f"{direction}_right",
                    "distance": float(np.hypot(dx, dy)),
                }
            )

    if a_x0 <= b_x0 and a_y0 <= b_y0 and a_x1 >= b_x1 and a_y1 >= b_y1:
        relationships.append(
            {"from": a_id, "to": b_id, "type": "contains", "distance": 0.0}
        )
    elif b_x0 <= a_x0 and b_y0 <= a_y0 and b_x1 >= a_x1 and b_y1 >= a_y1:
        relationships.append(
            {"from": b_id, "to": a_id, "type": "contains", "distance": 0.0}
        )

    # Близость по евклидову расстоянию
    euclidean = np.sqrt((a_cx - b_cx) ** 2 + (a_cy - b_cy) ** 2)
    if euclidean < near_threshold:
        relationships.append(
            {"from": a_id, "to": b_id, "type": "near", "distance": float(euclidean)}
        )

    for relation in relationships:
        _annotate_relationship(
            relation,
            a_bbox,
            b_bbox,
            a_centroid,
            b_centroid,
            a_id,
            a_level,
            b_level,
            h_overlap,
            v_overlap,
            h_align_threshold,
            v_align_threshold,
            near_threshold,
        )

    return relationships


def _annotate_relationship(
    relation,
    a_bbox,
    b_bbox,
    a_centroid,
    b_centroid,
    a_id,
    a_level,
    b_level,
    h_overlap,
    v_overlap,
    h_threshold,
    v_threshold,
    near_threshold,
):
    """Добавляет геометрическую оценку, независимую от уверенности сопоставления."""
    source_level, target_level = (
        (a_level, b_level) if relation["from"] == a_id else (b_level, a_level)
    )
    dx = abs(a_centroid[0] - b_centroid[0])
    dy = abs(a_centroid[1] - b_centroid[1])
    size_ratio = min(a_bbox[2] - a_bbox[0], b_bbox[2] - b_bbox[0]) / max(
        1, max(a_bbox[2] - a_bbox[0], b_bbox[2] - b_bbox[0])
    )
    kind = relation["type"]
    if kind == "aligned_horizontally":
        score = 1 - dy / max(h_threshold, 1)
        evidence = {
            "dy": round(float(dy), 2),
            "threshold": round(float(h_threshold), 2),
        }
    elif kind == "aligned_vertically":
        score = 1 - dx / max(v_threshold, 1)
        evidence = {
            "dx": round(float(dx), 2),
            "threshold": round(float(v_threshold), 2),
        }
    elif kind == "left_of":
        score = h_overlap * np.exp(
            -relation["distance"]
            / max(1, max(a_bbox[2] - a_bbox[0], b_bbox[2] - b_bbox[0]))
        )
        evidence = {
            "vertical_overlap": round(float(h_overlap), 2),
            "gap": relation["distance"],
        }
    elif kind == "above":
        score = v_overlap * np.exp(
            -relation["distance"]
            / max(1, max(a_bbox[3] - a_bbox[1], b_bbox[3] - b_bbox[1]))
        )
        evidence = {
            "horizontal_overlap": round(float(v_overlap), 2),
            "gap": relation["distance"],
        }
    elif kind == "near":
        score = 1 - relation["distance"] / max(near_threshold, 1)
        evidence = {"threshold": round(float(near_threshold), 2)}
    elif kind == "contains":
        score = 1.0
        evidence = {"bbox_containment": True}
    else:
        horizontal_fit = 1 - dx / max(
            1, 1.5 * max(a_bbox[2] - a_bbox[0], b_bbox[2] - b_bbox[0])
        )
        vertical_fit = 1 - abs(dy - source_level["typical_height"] * 0.7) / max(
            1, 1.5 * source_level["typical_height"]
        )
        score = 0.4 * horizontal_fit + 0.4 * vertical_fit + 0.2 * size_ratio
        evidence = {
            "dx": round(float(dx), 2),
            "dy": round(float(dy), 2),
            "width_ratio": round(float(size_ratio), 2),
            "source_level": source_level["level"],
            "source_baseline_y": round(float(source_level["baseline_y"]), 2),
            "target_offset_y": round(float(target_level["offset_y"]), 2),
            "region": source_level["region"],
        }
    relation["score"] = round(float(np.clip(score, 0, 1)), 3)
    relation["evidence"] = evidence


def select_sparse_relationships(
    components: List[Dict[str, Any]], relationships: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """Оставляет локальных соседей и сохраняет все наблюдения о вложенности."""
    by_id = {component["id"]: component for component in components}
    chosen = set()
    for relation in relationships:
        if relation["type"] == "contains":
            chosen.add(id(relation))
    for source in by_id:
        for kind in (
            "left_of",
            "above",
            "upper_right",
            "lower_right",
            "near",
            "aligned_horizontally",
            "aligned_vertically",
        ):
            candidates = [
                r for r in relationships if r["from"] == source and r["type"] == kind
            ]
            if candidates:
                chosen.add(id(min(candidates, key=lambda r: r["distance"])))
    return [r for r in relationships if id(r) in chosen]


def _overlap_1d(a_min: float, a_max: float, b_min: float, b_max: float) -> float:
    """Вычисляет долю перекрытия одномерных интервалов.

    Длина перекрытия делится на длину меньшего интервала.
    """
    overlap = max(0, min(a_max, b_max) - max(a_min, b_min))
    min_length = min(a_max - a_min, b_max - b_min)
    if min_length == 0:
        return 0
    return overlap / min_length
