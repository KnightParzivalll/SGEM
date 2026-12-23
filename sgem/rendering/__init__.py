"""Создание автономного документа LaTeX, компиляция PDF и рендер в изображение."""

from .latex import TypographySetup, build_document, compile_to_pdf, setup
from .pdf_rasterizer import pdf_to_image, pdf_to_images
from .renderer import render_formula, render_formulas
from .settings import (
    CompileOptions,
    RenderOptions,
    RenderRequest,
    Typography,
    TypographyValue,
)

__all__ = [
    "CompileOptions",
    "RenderOptions",
    "RenderRequest",
    "render_formulas",
    "pdf_to_images",
    "Typography",
    "TypographySetup",
    "TypographyValue",
    "build_document",
    "compile_to_pdf",
    "pdf_to_image",
    "render_formula",
    "setup",
]
