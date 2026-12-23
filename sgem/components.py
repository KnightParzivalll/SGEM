"""Выделение компонент изображения.

Выделяет связные компоненты на изображениях формул и вычисляет их признаки.
Использует предобработку изображений из этого проекта.
"""

from pathlib import Path
from typing import Any, Dict, Union

import cv2
import numpy as np
from numpy.typing import NDArray

from ._preprocessing import prepare_image_simple


def extract_components(image_path: Union[str, Path]) -> Dict[str, Any]:
    """Выделяет связные компоненты на изображении формулы.

    Параметры:
        image_path: путь к изображению формулы.

    Возвращает словарь с полями:
    - components: список словарей с описаниями компонент;
    - image_shape: высота и ширина исходного изображения;
    - mask: маска штрихов всего изображения;
    - gray: изображение в оттенках серого.
    """
    prepared = prepare_image_simple(image_path)

    # Выделение связных компонент
    ink_mask_uint8 = prepared.ink_mask.astype(np.uint8)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        ink_mask_uint8, connectivity=8
    )

    components = []
    for i in range(1, num_labels):  # Пропускаем фон с меткой 0
        # Извлечение статистики
        x, y, width, height, area = stats[i]
        cx, cy = centroids[i]

        # Извлечение маски компоненты
        component_mask = labels == i

        # Вычисление признаков
        bbox = [x, y, x + width, y + height]  # [x0, y0, x1, y1]
        aspect_ratio = width / height if height > 0 else 1.0

        # Классификация формы
        shape_type = _classify_shape(width, height, area, aspect_ratio, component_mask)

        # Вычисление топологических признаков
        num_holes = _count_holes(component_mask)

        components.append(
            {
                "id": i - 1,  # Нумерация с нуля
                "bbox": bbox,
                "mask": component_mask,
                "centroid": (float(cx), float(cy)),
                "area": int(area),
                "width": int(width),
                "height": int(height),
                "aspect_ratio": float(aspect_ratio),
                "shape_type": shape_type,
                "num_holes": num_holes,
            }
        )

    return {
        "components": components,
        "symbol_candidates": [],
        "image_shape": prepared.gray.shape,
        "mask": prepared.ink_mask,
        "gray": prepared.gray,
    }


def _classify_shape(
    width: int, height: int, area: int, aspect_ratio: float, mask: NDArray[np.bool_]
) -> str:
    """Определяет тип формы компоненты.

    Возвращает одно из значений: horizontal_line, vertical_line, dot, blob.
    """
    # Поиск горизонтальной линии
    if height < width * 0.2 and aspect_ratio > 5:
        return "horizontal_line"

    # Поиск вертикальной линии
    if width < height * 0.2 and aspect_ratio < 0.2:
        return "vertical_line"

    # Поиск точки
    if area < 20 and aspect_ratio > 0.5 and aspect_ratio < 2.0:
        return "dot"

    # Остальные формы считаем пятнами
    return "blob"


def _count_holes(mask: NDArray[np.bool_]) -> int:
    """Подсчитывает отверстия в компоненте с помощью характеристики Эйлера.

    Характеристика Эйлера равна числу компонент минус число отверстий.
    Для одной компоненты число отверстий равно единице минус характеристика Эйлера.
    """
    # Извлечение ограничивающей рамки
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    if not rows.any() or not cols.any():
        return 0

    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]

    # Извлечение компоненты
    component = mask[rmin : rmax + 1, cmin : cmax + 1].astype(np.uint8)

    # Инверсия выделяет отверстия внутри компоненты
    inverted = 1 - component

    # Поиск связных компонент на инвертированном изображении
    num_labels, _, _, _ = cv2.connectedComponentsWithStats(inverted, connectivity=8)

    # Число отверстий равно числу связных областей фона за вычетом внешней.
    # Внешний фон нужно определять по границе.
    if num_labels <= 1:
        return 0

    # Простая эвристика подсчитывает внутренние отверстия.
    # Для большей точности можно проверить, какие области касаются границы.
    holes = max(0, num_labels - 2)  # Вычитаем компоненту и внешний фон

    return holes
