"""Настройки автономного рендера TeX. Примеры приведены в README.md.

Настройки хранятся в изменяемых объектах. Публичные функции рендера
проверяют их при вызове, поэтому поля можно менять после создания объекта.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, get_args

type TypographyValue = str | int | float
type TeXTemplates = Mapping[str, str]
type MathStyle = Literal[
    "displaystyle", "textstyle", "scriptstyle", "scriptscriptstyle"
]

MATH_STYLES = get_args(MathStyle.__value__)
DEFAULT_SCRIPT_RATIO = 0.7
DEFAULT_SCRIPTSCRIPT_RATIO = 0.5
DEFAULT_LINE_HEIGHT_RATIO = 1.2
BUILTIN_FONT_PACKAGES = {
    "cm": "",
    "latin-modern": r"\usepackage{lmodern}",
    "newtx": r"\usepackage{newtxtext,newtxmath}",
    "newpx": r"\usepackage{newpxtext,newpxmath}",
}


def _validate_number(name: str, value: float, *, allow_zero: bool = False) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    if not math.isfinite(value) or value < 0 or (value == 0 and not allow_zero):
        bound = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must be finite and {bound}")


def _validate_string_sequence(name: str, values: Sequence[str]) -> None:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise TypeError(f"{name} must be a sequence of strings, not one string")
    if any(not isinstance(value, str) for value in values):
        raise TypeError(f"{name} must contain only strings")


def _validate_string_mapping(name: str, values: Mapping[str, str]) -> None:
    if not isinstance(values, Mapping) or any(
        not isinstance(key, str) or not isinstance(value, str)
        for key, value in values.items()
    ):
        raise TypeError(f"{name} must map strings to strings")


@dataclass(slots=True)
class Typography:
    """Типографика формулы, размеры и необязательные параметры шаблонов TeX.

    Размеры с суффиксом _pt задаются в пунктах TeX, математические интервалы — в mu.
    При None размер вычисляется из действующего базового размера по правилам ниже.
    Коэффициенты масштабируют заданные интервалы или метрики загруженного шрифта.
    """

    text_size_pt: float = 10.0
    line_height_pt: float | None = None  # None: 1.2 * text_size_pt.
    math_size_pt: float | None = None  # None: text_size_pt.
    script_size_pt: float | None = None  # None: 0.7 * math_size_pt.
    scriptscript_size_pt: float | None = None  # None: 0.5 * math_size_pt.
    # При None стиль определяет окружающее математическое окружение.
    math_style: MathStyle | None = "displaystyle"
    spacing_scale: float = 1.0
    thin_space_mu: float = 3.0
    medium_space_mu: float = 4.0
    thick_space_mu: float = 5.0
    script_space_pt: float = 0.5
    superscript_scale: float = 1.0
    subscript_scale: float = 1.0
    fraction_scale: float = 1.0
    custom: Mapping[str, TypographyValue] = field(default_factory=dict)
    custom_templates: TeXTemplates = field(default_factory=dict)

    def validate(self) -> None:
        """Отклоняет недопустимые значения до построения TeX или записи файлов."""
        _validate_number("text_size_pt", self.text_size_pt)
        for name in (
            "line_height_pt",
            "math_size_pt",
            "script_size_pt",
            "scriptscript_size_pt",
        ):
            value = getattr(self, name)
            if value is not None:
                _validate_number(name, value)
        for name in (
            "spacing_scale",
            "thin_space_mu",
            "medium_space_mu",
            "thick_space_mu",
            "script_space_pt",
            "superscript_scale",
            "subscript_scale",
            "fraction_scale",
        ):
            _validate_number(name, getattr(self, name), allow_zero=True)
        if self.math_style is not None and self.math_style not in MATH_STYLES:
            raise ValueError(f"math_style must be one of {MATH_STYLES}, or None")
        _validate_string_mapping("custom_templates", self.custom_templates)
        for name, template in self.custom_templates.items():
            if "{value}" not in template:
                raise ValueError(f"Typography template {name!r} must contain {{value}}")
        if not isinstance(self.custom, Mapping):
            raise TypeError("custom must map parameter names to strings or numbers")
        for name, value in self.custom.items():
            if not isinstance(name, str) or name not in self.custom_templates:
                raise ValueError(f"No typography template configured for {name!r}")
            if isinstance(value, bool) or not isinstance(value, (str, int, float)):
                raise TypeError(
                    f"Custom typography value {name!r} must be a string or number"
                )
            if isinstance(value, (int, float)) and not math.isfinite(value):
                raise ValueError(f"Custom typography value {name!r} must be finite")


@dataclass(slots=True)
class RenderOptions:
    """Настройки документа TeX, независимые от компилятора.

    font выбирает встроенный или пользовательский профиль. При None шрифт
    определяется классом документа и преамбулой. Пользовательские профили
    переопределяют встроенные. Пакеты, значения профиля и преамбула вставляются
    как исходный TeX без экранирования. body_preamble выполняется после встроенной
    типографики и до открытия математического режима.
    """

    document_class: str = "standalone"
    document_class_options: Sequence[str] = ("border=4pt",)
    packages: Sequence[str] = (r"\usepackage{amsmath,amssymb}",)
    font: str | None = "cm"
    font_packages: Mapping[str, str] = field(default_factory=dict)
    preamble: str = ""
    body_preamble: str = ""
    math_open: str = r"\("
    math_close: str = r"\)"
    typography: Typography = field(default_factory=Typography)

    def validate(self) -> None:
        for name in (
            "document_class",
            "preamble",
            "body_preamble",
            "math_open",
            "math_close",
        ):
            if not isinstance(getattr(self, name), str):
                raise TypeError(f"{name} must be a string")
        if not self.document_class.strip():
            raise ValueError("document_class must not be empty")
        _validate_string_sequence("document_class_options", self.document_class_options)
        _validate_string_sequence("packages", self.packages)
        _validate_string_mapping("font_packages", self.font_packages)
        if self.font is not None:
            if not isinstance(self.font, str):
                raise TypeError("font must be a profile name or None")
            if (
                self.font not in self.font_packages
                and self.font not in BUILTIN_FONT_PACKAGES
            ):
                raise ValueError(f"Unknown font profile: {self.font!r}")
        if not isinstance(self.typography, Typography):
            raise TypeError("typography must be a Typography instance")
        self.typography.validate()


@dataclass(slots=True)
class CompileOptions:
    """Настройки процесса Tectonic. Пути разрешаются относительно каталога вызова.

    По умолчанию executable ищется в PATH. При cache_dir=None сохраняется
    выбор кэша из окружения Tectonic или его настройки по умолчанию. environment
    переопределяет унаследованные переменные, а явно заданный cache_dir имеет
    приоритет над TECTONIC_CACHE_DIR. Дополнительные аргументы args передаются без оболочки.
    """

    executable: str | Path = "tectonic"
    cache_dir: str | Path | None = None
    environment: Mapping[str, str] = field(default_factory=dict)
    args: Sequence[str] = ()
    offline: bool = False
    timeout: float = 180.0  # Секунды.

    def validate(self) -> None:
        if not isinstance(self.executable, (str, Path)) or not str(self.executable):
            raise TypeError("executable must be a non-empty command name or path")
        if self.cache_dir is not None and not isinstance(self.cache_dir, (str, Path)):
            raise TypeError("cache_dir must be a path or None")
        _validate_string_mapping("environment", self.environment)
        _validate_string_sequence("args", self.args)
        if not isinstance(self.offline, bool):
            raise TypeError("offline must be a boolean")
        _validate_number("timeout", self.timeout)


@dataclass(slots=True)
class RenderRequest:
    """Одна формула с собственными настройками документа и типографики."""

    latex: str
    options: RenderOptions = field(default_factory=RenderOptions)

    def validate(self) -> None:
        if not isinstance(self.latex, str):
            raise TypeError("latex must be a string")
        if not isinstance(self.options, RenderOptions):
            raise TypeError("options must be a RenderOptions instance")
        self.options.validate()
