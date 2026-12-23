"""Подготовка входов, обучение и контрольная оценка SGEM-MSN."""

import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from ..resources import check


def checkpoint(folder):
    path = folder / "SGEM-MSN.pt"
    fields = (folder / "SHA256SUMS").read_text().split()
    if len(fields) != 2 or fields[1] != path.name:
        raise ValueError("Неверный формат SHA256SUMS")
    expected = fields[0]
    check(path, expected)
    return path, expected


def evaluate(data, weights, output):
    import torch

    from .network import Matcher, metrics, score
    from .train import annotated

    torch.set_num_threads(3)
    model = Matcher().to(memory_format=torch.channels_last)
    state = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict(state["net"])
    results = {}
    for split in ("test", "blind"):
        x, y = annotated(data, split)
        results[split] = metrics(score(model, x), y, 0.90)
    output.mkdir(parents=True, exist_ok=True)
    report = output / "components.json"
    report.write_text(json.dumps(results, indent=2) + "\n")
    print(report, report.read_text())


def run_components(args, resources):
    root = resources.root
    training = args.command == "train"
    folder = args.run_dir.resolve()
    if training:
        if args.steps < 1 or not 0 <= args.seed < 2**32:
            raise ValueError("Нужны steps > 0 и seed в диапазоне uint32")
        if folder.exists():
            raise ValueError("Каталог запуска уже существует. Задайте новый --run-dir.")
    elif args.model == "trained":
        weights, _ = checkpoint(folder)
    else:
        resources.ensure("model")
        weights = Path(
            os.environ.get(
                "SGEM_MSN_PATH", root / ".cache/resources/SGEM-MSN/SGEM-MSN.pt"
            )
        )
        if not weights.expanduser().is_file():
            weights = root / "sgem/models/SGEM-MSN.pt"
        weights = weights.expanduser()
        folder = root / "results"
    source = root / "data/components"
    parts = ["clean", "train", "validation", "val"] if training else ["test", "blind"]
    with TemporaryDirectory() as work:
        if (source / "frozen.sha256").is_file():
            data = source
            checks = {
                line[66:]: line[:64]
                for line in (source / "frozen.sha256").read_text().splitlines()
            }
            for name in parts:
                check(source / (name + ".npz"), checks[name + ".npz"])
        else:
            resources.ensure("components")
            data = Path(work)
            cmd = ["uv", "run", "--python", sys.executable]
            if resources.offline:
                cmd.append("--offline")
            subprocess.run(
                [*cmd, "scripts/prepare_components.py", source, data, *parts],
                cwd=root,
                check=True,
            )
        if training:
            from .train import run

            run(data, folder, args.seed, args.steps)
        else:
            evaluate(data, weights, folder)
