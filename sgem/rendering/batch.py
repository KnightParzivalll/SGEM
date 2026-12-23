"""Собирает совместимые запросы в PDF со страницами, обрезанными независимо друг от друга."""

from collections.abc import Sequence
from dataclasses import replace

from .latex import (
    _FONT_DIMENSION_GROUPS,
    _MATH_FONT_SIZES,
    _document_class,
    _font_packages,
    _tex_number,
    setup,
)
from .settings import RenderOptions, RenderRequest, Typography


def document_options(request: RenderRequest) -> RenderOptions:
    """Совместимость запросов для одного PDF определяется настройками преамбулы."""
    return replace(
        request.options,
        typography=Typography(),
        body_preamble="",
        math_open="",
        math_close="",
    )


def _saved_metrics() -> tuple[str, str]:
    save, restore = [], []
    for size in _MATH_FONT_SIZES:
        for indices in _FONT_DIMENSION_GROUPS.values():
            for index in indices:
                dimension = rf"\fontdimen{index}\{size}2"
                name = f"fmmetric{size}{index}"
                save.append(
                    rf"\expandafter\edef\csname {name}\endcsname{{\the{dimension}}}"
                )
                restore.append(rf"{dimension}=\csname {name}\endcsname\relax")
    return "%\n".join(save), "%\n".join(restore)


def build_batch_document(requests: Sequence[RenderRequest]) -> str:
    """Собирает автономный документ, в котором каждому запросу соответствует обрезанная страница.

    Перед сборкой вызывающий код группирует запросы по document_options.
    За глобальные присваивания в пользовательском TeX отвечает вызывающая сторона.
    """
    if not requests:
        raise ValueError("A PDF batch must contain at least one request")
    for request in requests:
        request.validate()
    common = document_options(requests[0])
    if common.document_class != "standalone":
        raise ValueError("Batch documents require the standalone document class")
    if any(document_options(request) != common for request in requests):
        raise ValueError("Batch requests must share document and font settings")
    options = replace(
        common,
        document_class_options=(
            *common.document_class_options,
            "multi=formulamatch",
        ),
    )
    preamble = [
        _document_class(options),
        *options.packages,
        _font_packages(options),
        options.preamble,
        r"\newenvironment{formulamatch}{}{}",
    ]
    bodies = []
    save, restore = _saved_metrics()
    for index, request in enumerate(requests):
        typography = setup(request.options.typography)
        size = _tex_number(request.options.typography.text_size_pt)
        # DeclareMathSizes допустима только в преамбуле. Сохраняем все объявления,
        # включая разные размеры индексов при одинаковом размере текста, для применения на каждой странице.
        preamble.extend(
            [
                typography.preamble,
                rf"\expandafter\let\expandafter\fmtempsizes\csname S@{size}\endcsname",
                rf"\expandafter\let\csname fmsizes{index}\endcsname\fmtempsizes",
            ]
        )
        body_lines = typography.body.splitlines()
        bodies.extend(
            [
                r"\begin{formulamatch}",
                rf"\expandafter\let\expandafter\fmtempsizes\csname fmsizes{index}\endcsname",
                rf"\expandafter\let\csname S@{size}\endcsname\fmtempsizes",
                r"\expandafter\let\expandafter\fmempty\csname @empty\endcsname",
                r"\global\expandafter\let\csname glb@currsize\endcsname\fmempty",
                body_lines[0],
                r"\setbox0=\hbox{$x_0^2$}",
                save,
                "\n".join(body_lines[1:]),
                request.options.body_preamble,
                request.options.math_open + typography.math_style,
                request.latex,
                request.options.math_close,
                # Присваивания fontdimen глобальны даже внутри группы TeX.
                restore,
                r"\end{formulamatch}",
            ]
        )
    return (
        "%\n".join([*preamble, r"\begin{document}", *bodies, r"\end{document}"]) + "\n"
    )
