"""Публичный интерфейс сравнения. Все оценки лежат в диапазоне [0, 1]."""

import re
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from .pipeline import compare_images
from .recovery import compare_guarded
from .rendering import CompileOptions, render_formula


@dataclass(frozen=True, slots=True)
class Pair:
    source_id: int
    render_id: int
    score: float | None


@dataclass(frozen=True, slots=True)
class Result:
    """Если графы не совмещены, оценки отсутствуют, но частичные пары доступны."""

    accepted: bool
    status: str
    similarity: float | None
    visual: float | None
    structural: float | None
    graph_matched: bool
    pairs: tuple[Pair, ...]
    retry: str | None
    vetoes: tuple[str, ...]

    def to_dict(self) -> dict:
        return asdict(self)


def _result(match: dict) -> Result:
    assessment = match["assessment"]
    retry = match.get("retry", {})
    scores = {
        (p["source_id"], p["render_id"]): float(p["score"])
        for p in match["msn"]["pairs"]
    }
    pairs = tuple(
        Pair(
            p["source_id"], p["render_id"], scores.get((p["source_id"], p["render_id"]))
        )
        for p in match["pairs"]
    )
    return Result(
        bool(match["final_accepted"]),
        match["final_status"],
        assessment["similarity"],
        assessment["visual_similarity"],
        assessment["structural_similarity"],
        bool(match["success"]),
        pairs,
        retry.get("proposed", {}).get("name"),
        tuple(retry.get("vetoes", ())),
    )


def compare(
    source: str | Path, candidate: str | Path, *, latex: str | None = None
) -> Result:
    """Сравнить два PNG. Текст LaTeX-кандидата позволяет повторить сопоставление без компиляции."""
    if latex is None:
        return _result(compare_images(source, candidate)[2])
    if not latex.strip():
        raise ValueError("Пустой LaTeX кандидата")
    # При повторном сопоставлении проверяются одиночные знаки, команды TeX должны остаться целыми.
    tokens = " ".join(re.findall(r"\\(?:left|right)\.|\\[a-zA-Z]+|\\.|\S", latex))
    return _result(compare_guarded(source, candidate, tokens)[2])


def compare_latex(
    source: str | Path, latex: str, *, compiler: CompileOptions | None = None
) -> Result:
    """Сравнить PNG с LaTeX-кандидатом, отрендеренным при 300 dpi."""
    if not latex.strip():
        raise ValueError("Пустой LaTeX кандидата")
    with TemporaryDirectory() as folder:
        path = Path(folder) / "candidate.png"
        root = Path(__file__).resolve().parents[1]
        binary = root / "tools/tectonic"
        if compiler is None and binary.is_file():
            compiler = CompileOptions(
                executable=binary, cache_dir=root / ".cache/tectonic", offline=True
            )
        with render_formula(latex, compile_options=compiler, dpi=300) as image:
            image.save(path)
        return compare(source, path, latex=latex)
