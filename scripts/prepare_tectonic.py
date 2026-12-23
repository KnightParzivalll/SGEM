"""Заполняет локальный кэш Tectonic для стандартных формул SGEM."""

import argparse
import shutil
import subprocess
from pathlib import Path

from sgem import CompileOptions, render_formula


def probe(binary, cache, offline):
    compiler = CompileOptions(
        executable=binary, cache_dir=cache, offline=offline, timeout=420
    )
    for formula in [
        r"\frac{a_i^2}{\sqrt{b}}=\sum_{j=1}^n j+\int_0^1 x\,dx",
        r"\begin{array}{cc}\mathbb{R}&\alpha\\\mathbf{x}&\infty\end{array}",
    ]:
        with render_formula(formula, compile_options=compiler, dpi=300) as image:
            image.load()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    binary = root / "tools/tectonic"
    if not binary.is_file():
        binary = shutil.which("tectonic")
    if not binary:
        parser.error("Установите Tectonic или запустите sgem setup.")
    cache = root / ".cache/tectonic"
    cache.mkdir(parents=True, exist_ok=True)
    try:
        try:
            probe(binary, cache, True)
        except (RuntimeError, ValueError, subprocess.SubprocessError, OSError):
            if args.offline:
                parser.error("Кэш TeX неполон. Запустите sgem setup с доступом к сети.")
            print(
                "Загрузка пакетов Tectonic. Первый запуск может занять несколько минут.",
                flush=True,
            )
            probe(binary, cache, False)
            probe(binary, cache, True)
    except (RuntimeError, ValueError, subprocess.SubprocessError, OSError) as exc:
        parser.exit(1, f"Ошибка Tectonic: {exc}\n")
    print(cache)


if __name__ == "__main__":
    main()
