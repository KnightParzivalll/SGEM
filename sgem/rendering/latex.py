"""Создаёт документы LaTeX с исходным текстом формул и компилирует их с помощью Tectonic.

Публичный API включает setup(Typography), build_document(latex, RenderOptions)
и compile_to_pdf(latex, output, ..., options=..., compile_options=...).
Настройки, значения по умолчанию и примеры приведены в README.md.
"""

import os
import re
import subprocess
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

from .filenames import normalize_pdf_filename
from .settings import (
    BUILTIN_FONT_PACKAGES,
    DEFAULT_LINE_HEIGHT_RATIO,
    DEFAULT_SCRIPT_RATIO,
    DEFAULT_SCRIPTSCRIPT_RATIO,
    CompileOptions,
    RenderOptions,
    Typography,
    TypographyValue,
)
from .utils import validate_portable_filename

__all__ = [
    "CompileOptions",
    "RenderOptions",
    "Typography",
    "TypographySetup",
    "TypographyValue",
    "build_document",
    "compile_to_pdf",
    "setup",
]


@dataclass(frozen=True)
class TypographySetup:
    """Фрагменты TeX с явно заданным местом в документе.

    preamble размещается перед begin{document}, body — после него вне
    математического режима, а math_style — сразу после открывающего разделителя формулы.
    """

    preamble: str
    body: str
    math_style: str


# Размеры шрифта традиционного семейства математических символов TeX (семейство 2).
_FONT_DIMENSION_GROUPS = {
    "fraction_scale": (8, 9, 10, 11, 12),
    "superscript_scale": (13, 14, 15),
    "subscript_scale": (16, 17),
}
_MATH_FONT_SIZES = ("textfont", "scriptfont", "scriptscriptfont")


def _tex_number(value: float) -> str:
    # TeX не принимает экспоненциальную запись Python для малых размеров.
    number = Decimal(str(value))
    if not number.is_finite():
        raise ValueError("Computed typography values must be finite")
    text = format(number, "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def _font_dimension_commands(typography: Typography) -> list[str]:
    # TODO: Реализовать эти метрики отдельно для шрифтов unicode-math.
    commands = []
    for setting, indices in _FONT_DIMENSION_GROUPS.items():
        factor = getattr(typography, setting)
        if factor == 1:
            continue
        for font_size in _MATH_FONT_SIZES:
            for index in indices:
                dimension = rf"\fontdimen{index}\{font_size}2"
                commands.append(rf"{dimension}={_tex_number(factor)}{dimension}\relax")
    if commands:
        # TeX загружает математические шрифты по мере необходимости. Размеры меняем после загрузки.
        commands.insert(0, r"\setbox0=\hbox{$x_0^2$}")
    return commands


def setup(typography: Typography | None = None) -> TypographySetup:
    """Проверяет настройки типографики и строит фрагменты для преамбулы, тела и математического режима.

    Размеры индексов по умолчанию определяются действующим размером формулы.
    Пользовательские шаблоны выполняются в теле последними и могут переопределять
    сгенерированные команды. Заменяется только заполнитель {value}. Остальные скобки TeX сохраняются.
    """
    typography = Typography() if typography is None else typography
    if not isinstance(typography, Typography):
        raise TypeError("typography must be a Typography instance")
    typography.validate()
    math_size = (
        typography.text_size_pt
        if typography.math_size_pt is None
        else typography.math_size_pt
    )
    script_size = (
        DEFAULT_SCRIPT_RATIO * math_size
        if typography.script_size_pt is None
        else typography.script_size_pt
    )
    scriptscript_size = (
        DEFAULT_SCRIPTSCRIPT_RATIO * math_size
        if typography.scriptscript_size_pt is None
        else typography.scriptscript_size_pt
    )
    line_height = (
        DEFAULT_LINE_HEIGHT_RATIO * typography.text_size_pt
        if typography.line_height_pt is None
        else typography.line_height_pt
    )
    preamble = (
        rf"\DeclareMathSizes{{{_tex_number(typography.text_size_pt)}}}"
        rf"{{{_tex_number(math_size)}}}"
        rf"{{{_tex_number(script_size)}}}{{{_tex_number(scriptscript_size)}}}"
    )
    body = [
        (
            rf"\fontsize{{{_tex_number(typography.text_size_pt)}pt}}"
            rf"{{{_tex_number(line_height)}pt}}\selectfont"
        ),
    ]
    for command, space in (
        ("thinmuskip", typography.thin_space_mu),
        ("medmuskip", typography.medium_space_mu),
        ("thickmuskip", typography.thick_space_mu),
    ):
        amount = _tex_number(space * typography.spacing_scale)
        body.append(rf"\{command}={amount}mu\relax")
    body.append(rf"\scriptspace={_tex_number(typography.script_space_pt)}pt\relax")
    body.extend(_font_dimension_commands(typography))
    body.extend(
        typography.custom_templates[name].replace(
            "{value}", value if isinstance(value, str) else _tex_number(value)
        )
        for name, value in typography.custom.items()
    )
    return TypographySetup(
        preamble=preamble,
        body="\n".join(body),
        math_style=""
        if typography.math_style is None
        else "\\" + typography.math_style,
    )


def _document_class(options: RenderOptions) -> str:
    arguments = ",".join(options.document_class_options)
    suffix = f"[{arguments}]" if arguments else ""
    return rf"\documentclass{suffix}{{{options.document_class}}}"


def _font_packages(options: RenderOptions) -> str:
    if options.font is None:
        return ""
    if options.font in options.font_packages:
        return options.font_packages[options.font]
    return BUILTIN_FONT_PACKAGES[options.font]


def build_document(latex: str, options: RenderOptions | None = None) -> str:
    """Создаёт полный документ TeX без записи файлов и запуска процессов.

    Исходный текст и дополнительные фрагменты TeX вставляются буквально. В преамбуле
    следуют класс, пакеты, профиль шрифтов, пользовательская преамбула и сгенерированные
    объявления. В теле следуют типографика, body_preamble и формула с разделителями.
    """
    if not isinstance(latex, str):
        raise TypeError("latex must be a string")
    options = RenderOptions() if options is None else options
    if not isinstance(options, RenderOptions):
        raise TypeError("options must be a RenderOptions instance")
    options.validate()
    typography = setup(options.typography)
    sections = [
        _document_class(options),
        *options.packages,
        _font_packages(options),
        options.preamble,
        typography.preamble,
        r"\begin{document}",
        typography.body,
        options.body_preamble,
        options.math_open + typography.math_style,
        latex,
        options.math_close,
        r"\end{document}",
    ]
    return "\n".join(section for section in sections if section) + "\n"


def compile_to_pdf(
    latex: str,
    output: str | Path,
    formula_filename: str = "formula.pdf",
    *,
    options: RenderOptions | None = None,
    compile_options: CompileOptions | None = None,
) -> Path:
    """Компилирует документ в существующую папку и возвращает путь к PDF.

    Рядом с PDF записывает <stem>.tex, <stem>.log и <stem>.engine.log. Расширение PDF
    приводится к нижнему регистру, как в выводе Tectonic. Ненулевой код завершения,
    ошибки TeX или шрифтов и отсутствие PDF приводят к RuntimeError. Ошибки файловой
    системы, запуска процесса и превышения времени ожидания передаются вызывающему коду.
    """
    return compile_document(
        build_document(latex, options),
        output,
        formula_filename,
        compile_options=compile_options,
    )


def compile_document(
    document: str,
    output: str | Path,
    formula_filename: str = "formula.pdf",
    *,
    compile_options: CompileOptions | None = None,
) -> Path:
    """Компилирует готовый документ с общими настройками Tectonic."""
    output = Path(output)
    if not output.is_dir():
        raise NotADirectoryError(f"Output directory does not exist: {output}")
    compile_options = CompileOptions() if compile_options is None else compile_options
    if not isinstance(compile_options, CompileOptions):
        raise TypeError("compile_options must be a CompileOptions instance")
    compile_options.validate()

    formula_filename = normalize_pdf_filename(formula_filename)
    formula_stem = Path(formula_filename).stem
    for suffix in (".tex", ".log", ".engine.log"):
        validate_portable_filename(formula_stem + suffix)
    tex_file = output / f"{formula_stem}.tex"
    tex_file.write_text(document, encoding="utf-8")

    env = os.environ.copy()
    env.update(compile_options.environment)
    if compile_options.cache_dir is not None:
        env["TECTONIC_CACHE_DIR"] = str(Path(compile_options.cache_dir).resolve())

    executable = compile_options.executable
    if isinstance(executable, Path) or os.path.dirname(executable):
        executable = str(Path(executable).resolve())
    command = [str(executable), "--untrusted", "--keep-logs"]
    if compile_options.offline:
        command.append("--only-cached")
    command.extend(
        [
            *compile_options.args,
            "--outdir",
            str(output.resolve()),
            str(tex_file.resolve()),
        ]
    )
    # TODO: Сохранять частичный журнал при сбое запуска или превышении времени ожидания.
    result = subprocess.run(
        command,
        check=False,
        env=env,
        cwd=output,
        capture_output=True,
        text=True,
        timeout=compile_options.timeout,
    )
    log = result.stdout + "\n" + result.stderr
    engine_log = output / f"{formula_stem}.engine.log"
    engine_log.write_text(log, encoding="utf-8")
    tex_log = output / f"{formula_stem}.log"
    full = log
    if tex_log.exists():
        full += "\n" + tex_log.read_text(encoding="utf-8", errors="replace")
    # TODO: Использовать структурированную диагностику вместо регулярных выражений, если движок её поддерживает.
    if result.returncode or re.search(
        r"Missing character|Undefined control sequence|LaTeX Error|invalid in math mode",
        full,
        re.IGNORECASE,
    ):
        raise RuntimeError(f"Invalid render: {output}; see {engine_log}")
    if re.search(r"size substitutions|Font shape .* undefined", full, re.IGNORECASE):
        raise RuntimeError(f"Font substitution: {output}; see {engine_log}")

    # TODO: Изолировать повторные компиляции, чтобы старый PDF не скрывал отсутствие нового файла.
    pdf = output / formula_filename
    if not pdf.is_file():
        raise RuntimeError(f"Tectonic produced no PDF: {output}; see {engine_log}")
    return pdf
