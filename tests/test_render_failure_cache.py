from gallery import build


def test_failed_formula_is_attempted_once_across_builds(monkeypatch, tmp_path):
    calls = []

    def fail(latex, **kwargs):
        calls.append(latex)
        raise RuntimeError("Invalid render: temporary path")

    monkeypatch.setattr(build, "CACHE", tmp_path)
    monkeypatch.setattr(build, "render_formula", fail)
    entries = [("one", r"\broken")]

    first = build.render_missing(entries, 300)
    second = build.render_missing(entries, 300)

    assert calls == [r"\broken"]
    assert (
        first
        == second
        == {"one": "Tectonic could not render this LaTeX (TeX or font error)."}
    )
