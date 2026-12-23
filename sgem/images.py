"""Строит графы компонент и диагностические изображения по исходному и отрендеренному растру."""

import base64
import io
from statistics import median

import cv2
import numpy as np
from PIL import Image

from .components import _classify_shape, extract_components
from .spatial import compute_spatial_relationships, select_sparse_relationships

COMPONENT_FIELDS = (
    "id",
    "bbox",
    "centroid",
    "area",
    "width",
    "height",
    "aspect_ratio",
    "shape_type",
    "source_component_ids",
)


def png_data(image):
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode(
        "ascii"
    )


def mask_data(mask, added=None):
    pixels = np.where(mask, 0, 255).astype(np.uint8)
    if added is not None and np.any(added):
        rgb = np.repeat(pixels[:, :, None], 3, axis=2)
        rgb[added] = (27, 171, 111)
        return png_data(rgb)
    return png_data(pixels)


def selective_bridge(gray, original, threshold):
    """Добавляет слабо выраженный серый пиксель только между противоположными сторонами двух компонент штриха."""
    _, labels, _, _ = cv2.connectedComponentsWithStats(original, connectivity=8)
    nearby = cv2.dilate(original, np.ones((3, 3), np.uint8)) > 0
    candidates = np.argwhere(
        (original == 0) & nearby & (gray <= min(235, threshold + 85))
    )
    added = np.zeros_like(original, dtype=bool)
    height, width = original.shape
    for y, x in candidates:
        neighbors = {}
        for yy in range(max(0, y - 1), min(height, y + 2)):
            for xx in range(max(0, x - 1), min(width, x + 2)):
                label = int(labels[yy, xx])
                if label:
                    neighbors.setdefault(label, []).append((xx - x, yy - y))
        if len(neighbors) < 2:
            continue
        directions = [
            min(vectors, key=lambda v: v[0] * v[0] + v[1] * v[1])
            for vectors in neighbors.values()
        ]
        if any(
            ax * bx + ay * by <= -1
            for i, (ax, ay) in enumerate(directions)
            for bx, by in directions[i + 1 :]
        ):
            added[y, x] = True
    return original | added.astype(np.uint8), added


def raw_graph(path):
    return extract_components(path)


def merge_nested_components(graph):
    """Объединяет мелкие замкнутые фрагменты в один узел графа, сохраняя исходные идентификаторы."""
    parts = graph["components"]
    if not parts:
        return graph, []
    typical_area = median(part["area"] for part in parts)
    typical_width = median(part["width"] for part in parts)
    typical_height = median(part["height"] for part in parts)
    parents = {}
    for child in parts:
        if child["area"] > 0.5 * typical_area:
            continue
        x0, y0, x1, y1 = child["bbox"]
        hosts = [
            host
            for host in parts
            if host["id"] != child["id"]
            and child["area"] <= 0.3 * host["area"]
            and host["width"] <= 3 * typical_width
            and host["height"] <= 3 * typical_height
            and host["bbox"][0] <= x0
            and host["bbox"][1] <= y0
            and host["bbox"][2] >= x1
            and host["bbox"][3] >= y1
        ]
        if hosts:
            parents[child["id"]] = min(hosts, key=lambda host: host["area"])["id"]

    def root(component_id):
        while component_id in parents:
            component_id = parents[component_id]
        return component_id

    members = {}
    for part in parts:
        members.setdefault(root(part["id"]), []).append(part)
    merged = []
    groups = []
    for part in parts:
        if part["id"] not in members:
            continue
        joined = members[part["id"]]
        area = sum(item["area"] for item in joined)
        updated = {
            **part,
            "area": area,
            "centroid": (
                sum(item["area"] * item["centroid"][0] for item in joined) / area,
                sum(item["area"] * item["centroid"][1] for item in joined) / area,
            ),
            "source_component_ids": [item["id"] for item in joined],
        }
        merged.append(updated)
        if len(joined) > 1:
            groups.append(
                {
                    "host_id": part["id"],
                    "child_ids": [
                        item["id"] for item in joined if item["id"] != part["id"]
                    ],
                    "host_area": part["area"],
                    "child_areas": [
                        item["area"] for item in joined if item["id"] != part["id"]
                    ],
                    "bbox": part["bbox"],
                }
            )
    return {**graph, "components": merged}, groups


def compact_graph(graph):
    parts = graph["components"]
    full = compute_spatial_relationships(parts)
    return {
        "components": [
            {key: part.get(key) for key in COMPONENT_FIELDS} for part in parts
        ],
        "relationships": full,
        "sparse_relationships": select_sparse_relationships(parts, full),
        "image_shape": list(graph["image_shape"]),
    }


def component_images(gray, mask, graph):
    """Вырезает каждый узел графа, скрывая пиксели других компонент."""
    _, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    images = {}
    for component in graph["components"]:
        x0, y0, x1, y1 = component["bbox"]
        members = [raw_id + 1 for raw_id in component["source_component_ids"]]
        owned = np.isin(labels[y0:y1, x0:x1], members)
        crop = np.where(owned, gray[y0:y1, x0:x1], 255).astype(np.uint8)
        padding = max(2, round(max(component["width"], component["height"]) * 0.12))
        crop = cv2.copyMakeBorder(
            crop, padding, padding, padding, padding, cv2.BORDER_CONSTANT, value=255
        )
        images[component["id"]] = png_data(crop)
    return images


def graph_from_mask(mask):
    count, labels, stats, centers = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    parts = []
    for i in range(1, count):
        x, y, width, height, area = (int(value) for value in stats[i])
        ratio = width / height if height else 1.0
        parts.append(
            {
                "id": i - 1,
                "bbox": [x, y, x + width, y + height],
                "centroid": [float(v) for v in centers[i]],
                "area": area,
                "width": width,
                "height": height,
                "aspect_ratio": ratio,
                "shape_type": _classify_shape(width, height, area, ratio, labels == i),
            }
        )
    return {"components": parts, "image_shape": mask.shape}


def filter_source_bridges(original, added):
    """Отклоняет перемычки от тонкой горизонтальной черты к другой фигуре."""
    _, labels, stats, _ = cv2.connectedComponentsWithStats(original, connectivity=8)
    if len(stats) <= 2:
        return added, 0, 0
    typical_height = median(int(part[cv2.CC_STAT_HEIGHT]) for part in stats[1:])
    kept = added.copy()
    rejected_line = 0

    def horizontal_line(part):
        width, height = int(part[cv2.CC_STAT_WIDTH]), int(part[cv2.CC_STAT_HEIGHT])
        return (
            width >= 2.0 * typical_height
            and height <= 0.3 * typical_height
            and width >= 6 * height
        )

    for y, x in np.argwhere(added):
        ids = [
            int(i)
            for i in np.unique(labels[max(0, y - 1) : y + 2, max(0, x - 1) : x + 2])
            if i
        ]
        line = False
        for index, first in enumerate(ids):
            for second in ids[index + 1 :]:
                a, b = stats[first], stats[second]
                a_line, b_line = horizontal_line(a), horizontal_line(b)
                line |= a_line != b_line
        if line:
            kept[y, x] = False
            rejected_line += 1
    return kept, rejected_line, 0


def process_image(
    raw, upscale=False, bridge=True, filter_source=False, target_count=None
):
    gray = raw["gray"]
    if upscale:
        gray = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_LANCZOS4)
    threshold, binary = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU
    )
    otsu_mask = (binary > 0).astype(np.uint8)
    mask, added = (
        selective_bridge(gray, otsu_mask, threshold)
        if bridge
        else (otsu_mask, np.zeros_like(otsu_mask, dtype=bool))
    )
    proposed = int(added.sum())
    rejected_line = rejected_large = 0
    if filter_source and bridge:
        added, rejected_line, rejected_large = filter_source_bridges(otsu_mask, added)
        mask = otsu_mask | added.astype(np.uint8)
    extracted = graph_from_mask(mask)
    merged, groups = merge_nested_components(extracted)
    filtered_count = len(merged["components"])
    no_bridge_count = None
    selected = True
    if target_count is not None:
        plain, plain_groups = merge_nested_components(graph_from_mask(otsu_mask))
        no_bridge_count = len(plain["components"])
        if abs(filtered_count - target_count) >= abs(no_bridge_count - target_count):
            selected = False
            mask = otsu_mask
            added = np.zeros_like(added)
            extracted, merged, groups = graph_from_mask(mask), plain, plain_groups
    return {
        "gray_image": png_data(gray) if upscale else None,
        "mask_image": mask_data(mask, added),
        "component_images": component_images(gray, mask, merged),
        "threshold": int(threshold),
        "bridge_pixels": int(added.sum()),
        "bridge_points": [[int(x), int(y)] for y, x in np.argwhere(added)],
        "bridge_proposed": proposed,
        "bridge_rejected_line": rejected_line,
        "bridge_rejected_large": rejected_large,
        "bridge_selected": selected,
        "filtered_count": filtered_count,
        "no_bridge_count": no_bridge_count,
        "before_merge": len(extracted["components"]),
        "groups": groups,
        "graph": compact_graph(merged),
    }
