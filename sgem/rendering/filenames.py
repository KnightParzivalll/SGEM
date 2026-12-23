"""Проверка имени PDF и нормализация расширения."""

from .utils import validate_portable_filename


def validate_pdf_filename(filename: str) -> None:
    """Требует переносимое имя PDF с непустой основой. Регистр расширения произвольный."""
    validate_portable_filename(filename)
    if not filename.lower().endswith(".pdf"):
        raise ValueError("filename must end with .pdf")

    stem = filename[:-4]
    if not stem or stem in {".", ".."}:
        raise ValueError("filename must include a name before .pdf")


def normalize_pdf_filename(filename: str) -> str:
    """Проверяет имя PDF и переводит расширение в нижний регистр, сохраняя основу имени.

    Пути, отсутствующее и неверное расширение вызывают ошибку.
    """
    validate_pdf_filename(filename)
    return filename[:-4] + ".pdf"
