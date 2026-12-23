"""Читает полные записи галереи без повторного запуска сети."""

import csv
import json
import os
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
P = HERE.parent
sys.path.insert(0, str(P))
from gallery.build import validate_dataset
from gallery.records import detail, index


def metrics(rows):
    counts = Counter(r["case"] for r in rows)
    tp, tn, fp, fn = [counts[k] for k in ("TP", "TN", "FP", "FN")]

    def ratio(a, b):
        return round(a / b, 6) if b else None

    return dict(
        n=len(rows),
        TP=tp,
        FN=fn,
        TN=tn,
        FP=fp,
        recall=ratio(tp, tp + fn),
        false_acceptance=ratio(fp, tn + fp),
        precision=ratio(tp, tp + fp) if tp + fn else None,
        accuracy=ratio(tp + tn, len(rows)) if tp + fn else None,
        f1=ratio(2 * tp, 2 * tp + fp + fn) if tp + fn else None,
        graph=sum(r["graph"] for r in rows),
        returned=sum(r["B"] for r in rows),
        new_fp=sum(r["B"] and not r["positive"] for r in rows),
        blocked=sum(bool(r["vetoes"]) for r in rows),
    )


def write(path, rows):
    with path.open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def analyze(ds):
    root = P / "data" / ds
    validate_dataset(root)
    run_root = Path(os.environ.get("SGEM_RUN_DIR", P))
    path = run_root / "gallery" / ("index.html" if ds == "r20" else ds + ".html")
    manifest = json.loads((root / "manifest.json").read_text())
    rows = []
    for q, s in zip(manifest, index(path), strict=True):
        i = q["id"]
        r = detail(path, i)
        m = r["matching"]
        a = m["assessment"]
        t = m.get("retry") or {}
        assert (
            s["id"] == i == r["id"]
            and s["matching"]["assessment"] == a
            and s["source_image"] == r["source_image"]
        )
        assert (
            r["latex"] == q["latex"]
            and r["reference"] == q["reference"]
            and r["positive"] == q["positive"]
        )
        accepted = m["final_accepted"]
        assert accepted == a["accepted"]
        case = ("T" if accepted == q["positive"] else "F") + ("P" if accepted else "N")
        assert case == s["case"] == r["case"]
        control = r.get("control_assessment", {})
        assert bool(control) != q["positive"]
        rows.append(
            dict(
                id=i,
                original_id=q.get("original_id", i),
                set=r["set"],
                positive=q["positive"],
                mutation=q["error"],
                band=q["band"],
                complexity=q["complexity"],
                graph=m["success"],
                pairs=len(m["pairs"]),
                visual_msn=a["visual_similarity"],
                structural=a["structural_similarity"],
                similarity=a["similarity"],
                accepted=accepted,
                case=case,
                status=m["final_status"],
                reason=(m["structure"] or {}).get("reason"),
                control_pass=control.get("accepted"),
                control_score=control.get("similarity"),
                A=accepted and not t,
                B=bool(accepted and t),
                method=t.get("proposed", {}).get("name", ""),
                vetoes=" ".join(t.get("vetoes", [])),
                initial=t.get("initial_status", m["final_status"]),
                row_fallback=m["row_fallback"],
                suite=q.get("suite", ds),
                pipeline_ms=r["pipeline_ms"],
            )
        )
    groups = []
    for feature in ["set", "band", "mutation", "complexity", "suite"]:
        for value in sorted(set(r[feature] for r in rows)):
            groups.append(
                dict(
                    feature=feature,
                    value=value,
                    **metrics([r for r in rows if r[feature] == value]),
                )
            )
    out = run_root / "results" / ds
    out.mkdir(parents=True, exist_ok=True)
    write(out / "formulas.csv", rows)
    write(out / "groups.csv", groups)
    controls = [r for r in rows if not r["positive"]]
    summary = dict(
        dataset=ds,
        **metrics(rows),
        unique_sources=len(set(r["original_id"] for r in rows)),
        base=metrics(
            [
                dict(
                    r,
                    case=("T" if r["A"] == r["positive"] else "F")
                    + ("P" if r["A"] else "N"),
                    B=False,
                )
                for r in rows
            ]
        ),
        paired=Counter(
            f"control_{int(r['control_pass'])}_candidate_{int(r['accepted'])}"
            for r in controls
        ),
        returned_by=Counter(r["method"] for r in rows if r["B"]),
        review_original=Counter(r["status"] for r in rows if r["case"] == "FN"),
        errors=Counter(r["mutation"] for r in rows if r["case"] == "FP"),
    )
    for k in ("graph", "blocked"):
        summary["base"].pop(k)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(ds, metrics(rows), summary["paired"])


if __name__ == "__main__":
    for ds in sys.argv[1:] or ["r20", "holdout", "stress"]:
        analyze(ds)
