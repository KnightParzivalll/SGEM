import hashlib
import io
import json

import pytest

from sgem import resources


def test_download(tmp_path, monkeypatch):
    payload = b"test"
    checksum = hashlib.sha256(payload).hexdigest()
    revision = "a" * 40
    entry = dict(
        name="SGEM-Components",
        repo="owner/example",
        revision=revision,
        files={"a b": checksum},
    )
    (tmp_path / "resources.json").write_text(
        json.dumps(dict(model=entry, components=entry))
    )
    res = resources.Resources(tmp_path)
    assert (
        res.url("model", "a b")
        == f"https://huggingface.co/owner/example/resolve/{revision}/a%20b"
    )
    calls = []

    def download(url, timeout):
        calls.append(url)
        return io.BytesIO(payload)

    monkeypatch.setattr(resources, "urlopen", download)
    res.ensure("components")
    res.ensure("components")
    assert calls == [
        f"https://huggingface.co/datasets/owner/example/resolve/{revision}/a%20b"
    ]
    path = tmp_path / "data/components/a b"
    assert path.read_bytes() == payload
    path.write_bytes(b"old")
    with pytest.raises(ValueError, match="SHA-256"):
        resources.fetch("https://example.invalid", path, "0" * 64)
    assert path.read_bytes() == b"old"
    res.offline = True
    with pytest.raises(ValueError, match="локальной"):
        res.ensure("components")
    assert len(calls) == 2


def test_unconfigured(tmp_path):
    with pytest.raises(ValueError, match="--source"):
        resources.fetch(None, tmp_path / "missing", "0" * 64)


def test_compare_reference(tmp_path):
    from sgem.cli import verify_results

    ref = tmp_path / "evaluation"
    out = tmp_path / "results/r20"
    for folder in (ref, out):
        folder.mkdir(parents=True)
        (folder / "summary.json").write_text('{"n":1}')
        (folder / "groups.csv").write_text("n\n1\n")
    verify_results(tmp_path, "r20")
    (out / "groups.csv").write_text("n\n2\n")
    with pytest.raises(ValueError, match="groups.csv"):
        verify_results(tmp_path, "r20")
    assert (ref / "groups.csv").read_text() == "n\n1\n"


def test_explicit_source_then_offline_cache(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    folder = tmp_path / "resources" / "SGEM-Components"
    folder.mkdir(parents=True)
    file = folder / "pairs"
    file.write_bytes(b"pairs")
    entry = dict(name=folder.name, repo=None, revision=None,
                 files={file.name: resources.digest(file)})
    (root / "resources.json").write_text(json.dumps(dict(components=entry)))
    with pytest.raises(ValueError, match="--source"):
        resources.Resources(root).ensure("components")
    resources.Resources(root, folder.parent, offline=True).ensure("components")
    resources.Resources(root, offline=True).ensure("components")
    assert (root / "data/components/pairs").read_bytes() == b"pairs"


def test_download_retry(tmp_path, monkeypatch):
    payload = b"retry"
    responses = iter([ConnectionResetError(), io.BytesIO(payload)])
    delays = []

    def download(url, timeout):
        result = next(responses)
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(resources, "urlopen", download)
    monkeypatch.setattr(resources, "sleep", delays.append)
    target = tmp_path / "weights"
    resources.fetch("https://example.invalid", target, hashlib.sha256(payload).hexdigest())
    assert delays == [1]
    assert target.read_bytes() == payload


def test_download_certificate_error(tmp_path, monkeypatch):
    import ssl
    from urllib.error import URLError

    def download(url, timeout):
        raise URLError(ssl.SSLCertVerificationError("certificate"))

    monkeypatch.setattr(resources, "urlopen", download)
    monkeypatch.setattr(resources, "sleep", lambda _: pytest.fail("Повтор при ошибке сертификата"))
    with pytest.raises(URLError):
        resources.fetch("https://example.invalid", tmp_path / "weights", "0" * 64)
