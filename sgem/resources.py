"""Локальный кэш и загрузка закреплённых версий ресурсов."""

import hashlib
import json
import os
import platform
import re
import shutil
import ssl
import subprocess
import sys
import tarfile
import tempfile
from http.client import IncompleteRead
from pathlib import Path
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import urlopen

BENCHMARKS = ("r20", "holdout", "stress")
ARCHIVE = "tectonic-0.17.0-x86_64-unknown-linux-musl.tar.gz"
TECTONIC_URL = (
    "https://github.com/tectonic-typesetting/tectonic/releases/download/tectonic%400.17.0/"
    + ARCHIVE
)
ARCHIVE_SHA = "8533d07f9ccbd7a65824b9e0459041bca34af1eb33daba48f59215593753a3b7"
BINARY_SHA = "a98aa59ad5c1df39a6c9e56cbfc5088f2b11d6c179c0130b97998e4bd46a46da"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check(path, expected):
    if digest(path) != expected:
        raise ValueError(f"SHA-256 не совпадает: {path}")


def fetch(source, target, expected, offline=False):
    if target.is_file() and digest(target) == expected:
        return
    if isinstance(source, Path):
        return _store(source.open("rb"), target, expected)
    if offline:
        raise ValueError(f"Нет проверенной локальной копии {target}")
    if not source:
        raise ValueError(
            "Репозиторий ещё не задан. Укажите --source DIR для локальных ресурсов."
        )
    for attempt in range(3):
        try:
            return _store(urlopen(source, timeout=90), target, expected)
        except (URLError, TimeoutError, ConnectionError, IncompleteRead, ssl.SSLError) as exc:
            if isinstance(exc, HTTPError):
                if exc.code not in (408, 429, 500, 502, 503, 504):
                    raise
                exc.close()
            if attempt == 2 or isinstance(
                getattr(exc, "reason", exc), ssl.SSLCertVerificationError
            ):
                raise
            print(f"Ошибка загрузки {target.name}. Повтор {attempt + 1} из 2.", flush=True)
            sleep(2 ** attempt)


def _store(stream, target, expected):
    with stream:
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            candidate = Path(tmp) / "download"
            with candidate.open("wb") as out:
                shutil.copyfileobj(stream, out)
            check(candidate, expected)
            candidate.replace(target)


class Resources:
    def __init__(self, root, source=None, offline=False):
        self.root = root
        self.source = Path(source).expanduser().resolve() if source else None
        self.offline = offline
        self.config = json.loads((root / "resources.json").read_text())
        self.cache = root / ".cache" / "resources"

    def url(self, key, name):
        entry = self.config[key]
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError("Недопустимый путь ресурса")
        if self.source:
            return self.source / entry["name"] / name
        repo, revision = entry["repo"], entry["revision"]
        if not repo or not revision:
            return None
        if not re.fullmatch(r"[0-9a-f]{40}", revision) or not re.fullmatch(
            r"[\w.-]+/[\w.-]+", repo
        ):
            raise ValueError("Укажите owner/name и полный SHA коммита Hugging Face")
        prefix = "" if key == "model" else "datasets/"
        return f"https://huggingface.co/{prefix}{quote(repo)}/resolve/{quote(revision, safe='')}/{quote(name)}"

    def ensure(self, key):
        item = self.config[key]
        if not re.fullmatch(r"SGEM-[A-Za-z0-9-]+", item["name"]):
            raise ValueError("Недопустимое имя каталога")
        files = item["files"]
        if key == "model":
            from .msn import load_model

            if "SGEM_MSN_PATH" in os.environ:
                load_model("SGEM-MSN")
                return
        if key in BENCHMARKS:
            target = self.root / "data" / key
            if target.exists():
                check(target / "frozen.sha256", files["metadata/frozen.sha256"])
                for line in (target / "frozen.sha256").read_text().splitlines():
                    check(target / line[66:], line[:64])
                print(f"{key}: проверено", flush=True)
                return
        dest = self.cache / item["name"]
        if key == "components":
            dest = self.root / "data/components"
        for name, expected in files.items():
            fetch(self.url(key, name), dest / name, expected, self.offline)
        if key in BENCHMARKS:
            cmd = ["uv", "run", "--python", sys.executable]
            if self.offline:
                cmd.append("--offline")
            subprocess.run(
                [*cmd, "scripts/restore_benchmark.py", dest], cwd=self.root, check=True
            )
        if key == "model":
            load_model("SGEM-MSN")
        print(f"{key}: {dest}", flush=True)

    def compiler(self):
        path = self.root / "tools/tectonic"
        if not path.exists():
            if platform.system() != "Linux" or platform.machine() != "x86_64":
                raise ValueError(
                    "Автоустановка Tectonic доступна на Linux x86-64. Используйте --no-tectonic."
                )
            archive = self.cache / ARCHIVE
            fetch(TECTONIC_URL, archive, ARCHIVE_SHA, self.offline)
            with (
                tarfile.open(archive, "r:gz") as tar,
                tempfile.TemporaryDirectory(dir=self.cache) as tmp,
            ):
                exe = Path(tmp) / "tectonic"
                with tar.extractfile("tectonic") as src, exe.open("wb") as out:
                    shutil.copyfileobj(src, out)
                check(exe, BINARY_SHA)
                path.parent.mkdir(exist_ok=True)
                exe.chmod(0o755)
                exe.replace(path)
        check(path, BINARY_SHA)
        subprocess.run(
            [
                sys.executable,
                "scripts/prepare_tectonic.py",
                *(["--offline"] if self.offline else []),
            ],
            cwd=self.root,
            check=True,
        )
