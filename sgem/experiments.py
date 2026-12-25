"""Дополнительные эксперименты статьи. Загруженные файлы сохраняются в локальном кэше."""

import os
import subprocess
import sys

from .resources import fetch

LEGACY = "https://huggingface.co/KnightParzivalll/SGEM-MSN-Legacy/resolve/b25cf996703f12940a8db294508fa5d0a677fe5a"
WEIGHTS = {
    "v2": "c9e0ebe29b650b03bf36a7e6e3c864f6b949b65bcd3c980cf4d691a991c59ccf",
    "v3": "b81a425ba1dfa40842307291dac4c3b373f5e6ec1f0379429d1159da2c1a48da",
    "v4": "2f1e86b91a89b7358a91c4508f236d961dc2f05642fc59578483e44a9919732b",
}
EXTERNAL = {
    "glyph.zip": (
        "https://drive.usercontent.google.com/download?id=1A1nXBWSTOWQbitYCaDXzwZX4FJK55jMy&export=download&confirm=t",
        "85ee0ff1f7aad5444902310e96e587fa5ff6c035d0973845115835a29d8c739d",
    ),
    "letter.onnx": (
        "https://huggingface.co/Sharath33/LETTER/resolve/1cea53b3b36cd70aa5bac566e96fd60baccecc6f/checkpoints/siamese_embedding.onnx",
        "a0ed0762b57ebf00fa1f780f6a748c0142db71bbb0362db25abbc8033f1d8031",
    ),
    "hub/checkpoints/alexnet-owt-7be5be79.pth": (
        "https://download.pytorch.org/models/alexnet-owt-7be5be79.pth",
        "7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02",
    ),
}


def run_experiments(args, resources):
    if "SGEM_MSN_PATH" in os.environ or "SGEM_TRAINED_SHA256" in os.environ:
        raise ValueError("Для сравнения снимите SGEM_MSN_PATH и SGEM_TRAINED_SHA256")
    root = resources.root
    cache = root / ".cache/experiments"
    cache.mkdir(parents=True, exist_ok=True)
    (root / "results/experiments").mkdir(parents=True, exist_ok=True)
    resources.ensure("model")
    uv = ["uv", "run"] + (["--offline"] if resources.offline else [])

    def run(*cmd):
        subprocess.run(cmd, cwd=root, check=True)

    if args.suite != "structure":
        for version, sha in WEIGHTS.items():
            name = f"SGEM-MSN-Legacy-{version}.pt"
            fetch(f"{LEGACY}/{name}", cache / name, sha, resources.offline)
        for part in ("test", "blind"):
            name = f"data/{part}.parquet"
            fetch(
                resources.url("components", name),
                root / "data/components" / name,
                resources.config["components"]["files"][name],
                resources.offline,
            )
        run(
            *uv,
            "--python",
            sys.executable,
            "scripts/prepare_components.py",
            "data/components",
            cache,
            "test",
            "blind",
        )
        if args.suite == "legacy":
            run(sys.executable, "experiments/visual.py", "--legacy")
        else:
            for name, (url, sha) in EXTERNAL.items():
                print(f"Проверка {name}", flush=True)
                fetch(url, cache / name, sha, resources.offline)
            run(*uv, "--python", "3.11", "experiments/glyph.py")
            run(
                *uv,
                "--frozen",
                "--with",
                "torchvision==0.29.0+cpu",
                "--with",
                "lpips==0.1.4",
                "--with",
                "scikit-image==0.26.0",
                "--with",
                "onnxruntime==1.32.0",
                "--index",
                "https://download.pytorch.org/whl/cpu",
                "python",
                "experiments/visual.py",
            )
    if args.suite in ("structure", "all"):
        resources.compiler()
        run(
            sys.executable,
            "experiments/structure.py",
            *(["--offline"] if resources.offline else []),
        )
