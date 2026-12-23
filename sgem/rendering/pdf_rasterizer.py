import math
from pathlib import Path

import pypdfium2 as pdfium
from PIL import Image


def pdf_to_image(pdf_path: str | Path, dpi: float = 240.0) -> Image.Image:
    """Растеризует одностраничный PDF и возвращает изображение Pillow в режиме RGB."""
    return pdf_to_images(pdf_path, dpi=dpi, expected_pages=1)[0]


def pdf_to_images(
    pdf_path: str | Path,
    dpi: float = 240.0,
    *,
    expected_pages: int | None = None,
) -> list[Image.Image]:
    """Растеризует страницы по порядку. Изображения сохраняют собственные пиксели после закрытия PDF."""
    path = Path(pdf_path)

    if not path.is_file():
        raise FileNotFoundError(f"PDF file does not exist: {path}")
    if not math.isfinite(dpi) or dpi <= 0:
        raise ValueError("dpi must be a positive, finite number")

    try:
        pdf = pdfium.PdfDocument(path)
    except Exception as exc:
        raise RuntimeError(f"Could not open PDF: {path}") from exc

    with pdf:
        page_count = len(pdf)
        if expected_pages is not None and page_count != expected_pages:
            raise ValueError(
                f"Expected {expected_pages} PDF pages, found {page_count}: {path}"
            )
        images = []
        try:
            for index in range(page_count):
                page = pdf[index]
                try:
                    bitmap = page.render(scale=dpi / 72)
                    try:
                        images.append(bitmap.to_pil().convert("RGB"))
                    finally:
                        bitmap.close()
                finally:
                    page.close()
        except Exception as exc:
            for image in images:
                image.close()
            raise RuntimeError(f"Could not render PDF page {index}: {path}") from exc
        return images
