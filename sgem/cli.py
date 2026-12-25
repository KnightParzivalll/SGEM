"""Установка и воспроизведение экспериментов из корня проекта."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from .resources import BENCHMARKS, Resources


def parser():
    cli = argparse.ArgumentParser(prog="sgem")
    commands = cli.add_subparsers(dest="command", required=True)
    for name, help_text in [
        ("train", "Обучить SGEM-MSN с нуля"),
        ("evaluate-model", "Проверить пары manual/test и blind"),
        ("setup", "Веса, Tectonic и по запросу наборы"),
        ("download", "Отдельный ресурс"),
        ("evaluate", "Полный прогон и сверка метрик"),
        ("experiments", "Сравнение компонентов и проверка интервалов"),
        ("gallery", "Открываемые локально HTML-страницы"),
    ]:
        p = commands.add_parser(name, help=help_text)
        p.add_argument(
            "--source",
            default=os.getenv("SGEM_SOURCE"),
            help="Локальный каталог репозиториев",
        )
        p.add_argument(
            "--offline", action="store_true", default=os.getenv("UV_OFFLINE") == "1"
        )
        if name in ("train", "evaluate-model", "evaluate"):
            p.add_argument("--run-dir", type=Path, default=Path("runs/metric"))
        if name in ("evaluate-model", "evaluate"):
            p.add_argument(
                "--model",
                choices=["reference", "trained"],
                default="trained" if name == "evaluate-model" else "reference",
            )
        if name == "train":
            p.add_argument("--seed", type=int, default=42)
            p.add_argument("--steps", type=int, default=3000)
        elif name == "evaluate-model":
            continue
        elif name == "experiments":
            p.add_argument("suite", nargs="?", choices=["all", "visual", "legacy", "structure"], default="all")
        elif name == "setup":
            p.add_argument("--benchmarks", action="store_true")
            p.add_argument("--no-tectonic", action="store_true")
        elif name == "download":
            p.add_argument("resource", choices=["model", "components", *BENCHMARKS])
        else:
            group = p.add_mutually_exclusive_group()
            group.add_argument("--all", action="store_true")
            group.add_argument("--dataset", choices=BENCHMARKS, default="r20")
            p.add_argument("--workers", type=int, default=2)
    return cli


def verify_results(root, ds):
    ref = root / "evaluation" / ("" if ds == "r20" else ds)
    out = root / "results" / ds
    for name in ("summary.json", "groups.csv"):
        expected = (ref / name).read_text()
        actual = (out / name).read_text()
        if name == "summary.json":
            expected, actual = json.loads(expected), json.loads(actual)
        if expected != actual:
            raise ValueError(f"{ds}: результат отличается от эталона, см. {out / name}")
    print(f"{ds}: совпадение с эталоном, {out}", flush=True)


def run(args, root):
    resources = Resources(root, args.source, args.offline)
    if args.command in ("train", "evaluate-model"):
        from .training.workflow import run_components

        return run_components(args, resources)
    if args.command == "experiments":
        from .experiments import run_experiments

        return run_experiments(args, resources)
    if args.command == "download":
        resources.ensure(args.resource)
        return
    trained = getattr(args, "model", None) == "trained"
    env = {"SGEM_RUN_DIR": str(root)}
    if trained:
        from .training.workflow import checkpoint

        folder = args.run_dir.resolve()
        path, digest = checkpoint(folder)
        env = dict(
            SGEM_MSN_PATH=str(path),
            SGEM_TRAINED_SHA256=digest,
            SGEM_RUN_DIR=str(folder),
        )
        (folder / "gallery").mkdir(exist_ok=True)
    else:
        resources.ensure("model")
    if args.command == "setup":
        if args.benchmarks:
            for ds in BENCHMARKS:
                resources.ensure(ds)
        if not args.no_tectonic:
            resources.compiler()
        return
    if args.workers < 1:
        raise ValueError("--workers должен быть положительным")

    def execute(*argv):
        subprocess.run(
            [sys.executable, "-u", *argv],
            cwd=root,
            check=True,
            env=dict(
                os.environ,
                **env,
                OMP_NUM_THREADS="1",
                OPENBLAS_NUM_THREADS="1",
                OPENCV_FOR_THREADS_NUM="1",
            ),
        )

    for ds in BENCHMARKS if args.all else [args.dataset]:
        resources.ensure(ds)
        page = (
            (folder if trained else root)
            / "gallery"
            / ("index.html" if ds == "r20" else ds + ".html")
        )
        details = page.with_name(page.stem + "_data")
        if (
            args.command == "gallery"
            and page.is_file()
            and all(
                (details / (row["id"] + ".js")).is_file()
                for row in json.loads(
                    (root / "data" / ds / "manifest.json").read_text()
                )
            )
        ):
            execute("gallery/refresh.py", ds)
        else:
            execute(
                "gallery/build.py",
                "--dataset",
                ds,
                "--workers",
                str(args.workers),
                "--output",
                str(page),
            )
        if args.command == "evaluate":
            execute("evaluation/compare_formulas.py", ds)
            if trained:
                print((folder / "results" / ds / "summary.json").read_text())
            else:
                verify_results(root, ds)
        print(page.as_uri(), flush=True)


def main():
    cli = parser()
    args = cli.parse_args()
    root = Path.cwd()
    if (
        not (root / "resources.json").is_file()
        or not (root / "gallery/build.py").is_file()
    ):
        cli.error("Перейдите в корень репозитория SGEM.")
    try:
        run(args, root)
    except (OSError, ValueError, subprocess.CalledProcessError, RuntimeError) as exc:
        cli.exit(1, f"SGEM: {exc}\n")
