"""Сравнивает исходный PNG формулы с её рендером."""

from statistics import median
from time import perf_counter

from .msn import GLYPH_THRESHOLD, PairCache, verify
from .images import process_image, raw_graph
from .matching import match_spatial_graphs
from .scoring import FORMULA_THRESHOLD, assess_formula
from .structure import structural


def compare_images(
    source_path,
    render_path,
    *,
    glyph_threshold=GLYPH_THRESHOLD,
    formula_threshold=FORMULA_THRESHOLD,
    glyph_model="SGEM-MSN",
):
    """Возвращает оба обработанных графа, соответствия между ними и измерения этапа предобработки."""
    started = perf_counter()
    source_raw, render_raw = raw_graph(source_path), raw_graph(render_path)
    median_height = (
        median(part["height"] for part in source_raw["components"])
        if source_raw["components"]
        else 0
    )
    upscaled = median_height <= 8
    render = process_image(render_raw, bridge=False)
    source = process_image(
        source_raw,
        upscaled,
        filter_source=True,
        target_count=len(render["graph"]["components"]),
    )
    return evaluate(
        source,
        render,
        glyph_model,
        glyph_threshold,
        formula_threshold,
        started,
        median_height,
        upscaled,
        len(source_raw["components"]),
        len(render_raw["components"]),
    )


def evaluate(
    source,
    render,
    glyph_model="SGEM-MSN",
    glyph_threshold=GLYPH_THRESHOLD,
    formula_threshold=FORMULA_THRESHOLD,
    started=None,
    median_height=None,
    upscaled=False,
    ns=None,
    nr=None,
):
    started = started or perf_counter()
    distance = PairCache(
        source["component_images"], render["component_images"], glyph_model
    )
    matching = match_spatial_graphs(source["graph"], render["graph"], distance)
    graph_done = perf_counter()
    if matching["success"]:
        check = verify(
            matching,
            source["component_images"],
            render["component_images"],
            glyph_threshold,
            model=glyph_model,
            cache=distance,
        )
    else:
        check = {
            "status": "skipped",
            "accepted": False,
            "threshold": glyph_threshold,
            "pairs": [],
            "confirmed": 0,
            "minimum": None,
            "model": glyph_model,
        }
    glyph_done = perf_counter()
    matching["structure"] = (
        structural(source["graph"], render["graph"], matching["pairs"])
        if matching["success"]
        else None
    )
    assessment = assess_formula(matching, check, formula_threshold)
    finished = perf_counter()
    matching["msn"] = check
    matching["assessment"] = assessment
    matching["final_accepted"] = assessment["accepted"]
    matching["final_status"] = assessment["status"]
    return (
        source,
        render,
        matching,
        {
            "graph_ms": round((graph_done - started) * 1000, 2),
            "glyph_ms": round((glyph_done - graph_done) * 1000, 2),
            "structure_ms": round((finished - glyph_done) * 1000, 2),
            "median_height": median_height,
            "upscaled": upscaled,
            "source_initial_count": ns,
            "render_initial_count": nr,
        },
    )
