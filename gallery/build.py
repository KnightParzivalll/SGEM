"""Рендерит LaTeX и сравнивает два пространственных графа без построения графа структуры LaTeX."""

import argparse
import base64
import json
import sys
from functools import lru_cache
from pathlib import Path
from time import perf_counter

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(PROJECT))

import hashlib
from concurrent.futures import ProcessPoolExecutor
from tempfile import TemporaryDirectory

from gallery.candidates import candidate_options, score_candidate_options
from sgem.recovery import compare_guarded
from sgem.rendering import CompileOptions, render_formula

DATASET = PROJECT / "data/r20"
DPI = 300
COMPILER = CompileOptions(
    executable=PROJECT / "tools/tectonic"
    if (PROJECT / "tools/tectonic").is_file()
    else "tectonic",
    cache_dir=PROJECT / ".cache/tectonic",
    offline=True,
)


# Отдельный кэш для рендера формул вне контрольных наборов.
CACHE = PROJECT / ".cache" / "gallery-renders"


def render_missing(entries, dpi):
    CACHE.mkdir(parents=True, exist_ok=True)
    pending = [
        (key, latex)
        for key, latex in entries
        if not (CACHE / f"{key}.png").exists()
        and not (CACHE / f"{key}.error.txt").exists()
    ]
    errors = {}
    for index, (key, latex) in enumerate(pending, 1):
        try:
            with render_formula(latex, compile_options=COMPILER, dpi=dpi) as image:
                image.save(CACHE / f"{key}.png")
        except Exception as exc:
            message = str(exc)
            if message.startswith("Invalid render:"):
                message = "Tectonic could not render this LaTeX (TeX or font error)."
            elif message.startswith("Font substitution:"):
                message = "Tectonic reported font substitution; render rejected."
            errors[key] = message.splitlines()[-1][:300]
            (CACHE / f"{key}.error.txt").write_text(errors[key])
        if index % 25 == 0 or index == len(pending):
            print(f"Rendered {index}/{len(pending)} missing formulas once", flush=True)
    for key, _ in entries:
        failure = CACHE / f"{key}.error.txt"
        if failure.exists() and not (CACHE / f"{key}.png").exists():
            errors[key] = failure.read_text()
    return errors


def validate_dataset(root=DATASET):
    for line in (root / "frozen.sha256").read_text().splitlines():
        digest, name = line.split("  ", 1)
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch: {name}")


def image_data(path):
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode(
        "ascii"
    )


def build_one(job):
    item, output, rerender, dataset = job
    formula_id = item["id"]
    source_path = dataset / item["source"]
    render_path = dataset / item["candidate"]
    row = dict(
        id=formula_id,
        original_id=item.get("original_id", item["id"]),
        suite=item.get("suite", dataset.name),
        set=item["group"].upper(),
        latex=item["latex"],
        reference=item["reference"],
        mutation=item["error"],
        band=item["band"],
        median_px=item["median_px"],
        positive=item["positive"],
        complexity=item["complexity"],
        render_ms=None,
    )
    row["source_image"] = image_data(source_path)
    if rerender:
        with TemporaryDirectory() as tmp:
            t = perf_counter()
            with render_formula(
                item["latex"], compile_options=COMPILER, dpi=DPI
            ) as img:
                render_path = Path(tmp) / "render.png"
                img.save(render_path)
            row["render_ms"] = round(1000 * (perf_counter() - t), 2)
            return compare(item, row, source_path, render_path, output, dataset)
    return compare(item, row, source_path, render_path, output, dataset)


@lru_cache(maxsize=512)
def cached_control(reference, source, control):
    with TemporaryDirectory() as tmp:
        a, b = Path(tmp) / "source.png", Path(tmp) / "control.png"
        a.write_bytes(source)
        b.write_bytes(control)
        return compare_guarded(a, b, reference)[2]["assessment"]


def compare(item, row, source_path, render_path, output, dataset):
    started = perf_counter()
    source, render, matching, measurements = compare_guarded(
        source_path, render_path, item["latex"]
    )
    candidates = candidate_options(source["graph"], render["graph"], matching)
    elapsed_ms = round((perf_counter() - started) * 1000, 2)
    score_candidate_options(
        candidates, source["component_images"], render["component_images"]
    )
    row.update(
        {
            "render_image": image_data(render_path),
            "source_mask_image": source["mask_image"],
            "render_mask_image": render["mask_image"],
            "source_gray_image": source["gray_image"],
            "source_component_images": source["component_images"],
            "render_component_images": render["component_images"],
            "source_graph": source["graph"],
            "render_graph": render["graph"],
            "matching": matching,
            "candidate_options": candidates,
            "source_groups": source["groups"],
            "render_groups": render["groups"],
            "source_bridge_points": source.get("bridge_points", []),
            "render_bridge_points": render["bridge_points"],
            "source_bridge_pixels": source.get("bridge_pixels", 0),
            "source_bridge_proposed": source.get("bridge_proposed", 0),
            "source_bridge_rejected_line": source.get("bridge_rejected_line", 0),
            "source_bridge_rejected_large": source.get("bridge_rejected_large", 0),
            "source_bridge_selected": source.get("bridge_selected", 0),
            "source_filtered_count": source.get("filtered_count", 0),
            "source_no_bridge_count": source.get("no_bridge_count", 0),
            "render_bridge_pixels": render["bridge_pixels"],
            "source_threshold": source["threshold"],
            "render_threshold": render["threshold"],
            "source_before_merge": source.get("before_merge", 0),
            "render_before_merge": render["before_merge"],
            **measurements,
            "pipeline_ms": elapsed_ms,
            "total_ms": None,
        }
    )

    if row["render_ms"] is not None:
        row["total_ms"] = row["render_ms"] + elapsed_ms
    if not item["positive"]:
        control = dataset / item["control"]
        row["control_image"] = image_data(control)
        if dataset.name == "stress":
            source_path = dataset / "source" / (item["id"] + ".png")
            row["control_assessment"] = cached_control(
                item["reference"], source_path.read_bytes(), control.read_bytes()
            )
        else:
            row["control_assessment"] = compare_guarded(
                source_path, control, item["reference"]
            )[2]["assessment"]
    row["case"] = ("T" if matching["final_accepted"] == item["positive"] else "F") + (
        "P" if matching["final_accepted"] else "N"
    )
    path = output.parent / (output.stem + "_data") / (item["id"] + ".js")
    path.write_text(
        "showFormula("
        + json.dumps(
            row, ensure_ascii=False, separators=(",", ":"), default=lambda v: v.item()
        )
        + ");"
    )
    return compact(row)


def compact(row):
    r = {
        k: row[k]
        for k in [
            "id",
            "set",
            "latex",
            "reference",
            "positive",
            "band",
            "case",
            "mutation",
            "complexity",
        ]
    }
    r["original_id"] = row.get("original_id", row["id"])
    m = row["matching"]
    r["matching"] = {
        k: m[k]
        for k in [
            "success",
            "final_accepted",
            "coverage_complete",
            "geometry_consistent",
            "assessment",
            "shape_changed_sources",
            "unmatched_source",
            "unmatched_render",
        ]
    }
    r["matching"]["retry"] = m.get("retry")
    r["matching"]["row_fallback"] = m["row_fallback"]
    r["source_image"] = row["source_image"]
    return r


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset", choices=["r20", "holdout", "stress"], default="r20"
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--rerender", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    dataset = PROJECT / "data" / args.dataset
    validate_dataset(dataset)
    if args.limit is not None and (args.limit < 1 or not args.output):
        parser.error("--limit требует положительное число и отдельный --output")
    if not args.output:
        args.output = HERE / (
            ("index" if args.dataset == "r20" else args.dataset) + ".html"
        )
    output = args.output.resolve()
    folder = output.parent / (output.stem + "_data")
    folder.mkdir(parents=True, exist_ok=True)
    entries = json.loads((dataset / "manifest.json").read_text())[: args.limit]
    jobs = [(item, output, args.rerender, dataset) for item in entries]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for i, row in enumerate(executor.map(build_one, jobs), 1):
            rows.append(row)
            if i % 100 == 0:
                print(f"Processed {i}/{len(entries)}", flush=True)
    write_index(rows, output, dataset)


def write_index(rows, output, dataset):
    payload = json.dumps(
        rows, ensure_ascii=False, separators=(",", ":"), default=lambda v: v.item()
    ).replace("<", r"\u003c")
    template = (HERE / "template.html").read_text()
    if dataset.name == "demo-inputs":
        start = template.index("<nav>")
        end = template.index("</nav>", start) + len("</nav>")
        template = template[:start] + "<nav>Синтетические примеры</nav>" + template[end:]
    output.write_text(
        template
        .replace(
            "SGEM-2000 · R20",
            {
                "r20": "SGEM-2000 · R20",
                "holdout": "SGEM-Holdout · 500",
                "stress": "SGEM-Stress · 1500",
                "demo-inputs": "Демонстрация SGEM",
            }[dataset.name],
        )
        .replace("/*__CSS__*/", (HERE / "style.css").read_text())
        .replace(
            "/*__JS__*/",
            "\n".join(
                (HERE / f).read_text() for f in ("graphs.js", "browse.js", "detail.js")
            ),
        )
        .replace("/*__DETAILS__*/", json.dumps(output.stem + "_data"))
        .replace("/*__DATA__*/", payload)
    )
    print(f"Wrote {output}: {len(rows)} formulas")


if __name__ == "__main__":
    main()
