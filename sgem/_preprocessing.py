"""Подготовка монохромного растра и маски чернил."""

from pathlib import Path
from typing import Union

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image


class PreparedImage:
    """Результат подготовки изображения."""

    def __init__(self, gray: NDArray, ink_mask: NDArray):
        self.gray = gray
        self.ink_mask = ink_mask


def prepare_image_simple(source: Union[str, Path]) -> PreparedImage:
    """Упрощённая подготовка изображения.

    Загружает изображение, переводит его в оттенки серого и строит маску штрихов по порогу Оцу.
    """
    # Загрузка изображения
    with Image.open(source) as img:
        # Преобразование в оттенки серого
        if img.mode not in {"1", "L"}:
            img = img.convert("L")
        gray = np.array(img, dtype=np.uint8)

    # Построение маски штрихов по порогу Оцу
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    ink_mask = binary.astype(bool)

    return PreparedImage(gray, ink_mask)
