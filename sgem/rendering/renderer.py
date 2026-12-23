"""API рендера формул LaTeX в растровые изображения через PDF."""

import math
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from .batch import build_batch_document, document_options
from .latex import compile_document, compile_to_pdf
from .pdf_rasterizer import pdf_to_image, pdf_to_images
from .settings import CompileOptions, RenderOptions, RenderRequest


def render_formula(
    latex: str,
    *,
    options: RenderOptions | None = None,
    compile_options: CompileOptions | None = None,
    dpi: float = 240.0,
) -> Image.Image:
    """Рендерит исходный LaTeX в независимое изображение Pillow в режиме RGB.

    options задаёт документ, шрифт и типографику, compile_options настраивает
    Tectonic. dpi задаёт положительное конечное разрешение растра. Временные файлы
    удаляются и при успехе, и при ошибке. Если нужны PDF и журналы, вызовите compile_to_pdf.
    """
    if not math.isfinite(dpi) or dpi <= 0:
        raise ValueError("dpi must be a positive, finite number")
    with TemporaryDirectory(prefix="formula-render-") as output:
        # TODO: Включать диагностику компилятора в ошибки до удаления журналов.
        pdf_path = compile_to_pdf(
            latex,
            Path(output),
            options=options,
            compile_options=compile_options,
        )
        return pdf_to_image(pdf_path, dpi=dpi)


def render_formulas(
    requests: Sequence[RenderRequest],
    *,
    compile_options: CompileOptions | None = None,
    dpi: float = 240.0,
) -> list[Image.Image]:
    """Рендерит пакет запросов и возвращает по одному RGB-изображению в порядке входных данных.

    Совместимые документы класса standalone компилируются одним вызовом. Разные
    шрифты или преамбулы образуют отдельные пакеты. Для остальных классов документы
    обрабатываются по одному. Настройки компилятора и DPI общие для всех запросов.
    Пустой вход даёт пустой список. При ошибке частичные результаты не возвращаются.
    """
    if not math.isfinite(dpi) or dpi <= 0:
        raise ValueError("dpi must be a positive, finite number")
    if isinstance(requests, (str, bytes)) or not isinstance(requests, Sequence):
        raise TypeError("requests must be a sequence of RenderRequest instances")
    compiler = CompileOptions() if compile_options is None else compile_options
    if not isinstance(compiler, CompileOptions):
        raise TypeError("compile_options must be a CompileOptions instance")
    compiler.validate()
    groups: list[list[tuple[int, RenderRequest]]] = []
    for index, request in enumerate(requests):
        if not isinstance(request, RenderRequest):
            raise TypeError("requests must contain RenderRequest instances")
        request.validate()
        key = document_options(request)
        for group in groups:
            if (
                key.document_class == "standalone"
                and document_options(group[0][1]) == key
            ):
                group.append((index, request))
                break
        else:
            groups.append([(index, request)])

    results: dict[int, Image.Image] = {}
    try:
        for group in groups:
            items = [request for _, request in group]
            if items[0].options.document_class != "standalone":
                images = [
                    render_formula(
                        items[0].latex,
                        options=items[0].options,
                        compile_options=compiler,
                        dpi=dpi,
                    )
                ]
            else:
                document = build_batch_document(items)
                with TemporaryDirectory(prefix="formula-batch-") as output:
                    pdf = compile_document(
                        document, Path(output), compile_options=compiler
                    )
                    images = pdf_to_images(pdf, dpi=dpi, expected_pages=len(items))
            results.update(
                (index, image) for (index, _), image in zip(group, images, strict=True)
            )
    except BaseException:
        for image in results.values():
            image.close()
        raise
    return [results[index] for index in range(len(requests))]
