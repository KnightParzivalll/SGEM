"""Ограниченные повторы после отказа при первом сопоставлении."""

import base64

import cv2
import numpy as np

from .msn import decode, norm, predict
from .images import (
    compact_graph,
    component_images,
    graph_from_mask,
    mask_data,
    merge_nested_components,
    png_data,
    process_image,
)
from .pipeline import evaluate
from .scoring import summarize


def gray_image(data):
    return cv2.imdecode(
        np.frombuffer(base64.b64decode(data.split(",")[1]), np.uint8), 0
    )


def joint(side, parts):
    x, y = min(c["bbox"][0] for c in parts), min(c["bbox"][1] for c in parts)
    z, w = max(c["bbox"][2] for c in parts), max(c["bbox"][3] for c in parts)
    im = np.full((w - y, z - x), 255, np.uint8)
    for c in parts:
        b = gray_image(side["component_images"][c["id"]])
        pad = (b.shape[0] - c["height"]) // 2
        i, j, u, v = c["bbox"]
        im[j - y : v - y, i - x : u - x] = np.minimum(
            im[j - y : v - y, i - x : u - x], b[pad : pad + v - j, pad : pad + u - i]
        )
    return norm(im)


def plausible(c, t):
    x, y, u, v = c["bbox"]
    a, b, e, f = t["bbox"]
    h = v - y
    return (
        max(t["width"], t["height"]) <= 0.55 * h
        and 0 <= y - f < 0.65 * h
        and x - 0.2 * h <= (a + e) / 2 <= u + 0.2 * h
        and c["width"] <= h
    )


def mask_change(orig, mask):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(orig)
    retained = np.bincount(labels[mask > 0], minlength=n)[1:]
    area = stats[1:, cv2.CC_STAT_AREA]
    lost = area[retained == 0]
    return dict(
        area_change=abs(float(mask.sum()) / max(1, int(orig.sum())) - 1),
        lost=int(lost.max(initial=0)),
        lost_count=len(lost),
        retained=float((retained / area).min(initial=1.0)),
    )


def alternate(gray, up, target):
    for switch in [False, True]:
        large = up != switch
        img = (
            cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_LANCZOS4)
            if large
            else gray
        )
        t, binary = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        for shift in [15, -15, 30, -30] + ([45, -45] if switch else []):
            threshold = min(230, max(25, t + shift))
            mask = np.uint8(img <= threshold)
            if abs(cv2.connectedComponents(mask)[0] - 1 - target) > max(4, target // 5):
                continue
            raw = graph_from_mask(mask)
            g, groups = merge_nested_components(raw)
            if len(g["components"]) != target:
                continue
            source = dict(
                graph=compact_graph(g),
                component_images=component_images(img, mask, g),
                threshold=threshold,
                mask_image=mask_data(mask),
                groups=groups,
                gray_image=png_data(img) if large else None,
            )
            return source, dict(
                shift=shift, switch=switch, **mask_change(np.uint8(binary > 0), mask)
            )
    return None, {}


def diagnostics(a, b, m, z):
    left, right = [{v["id"]: v for v in x["graph"]["components"]} for x in (a, b)]
    pairs = m["msn"]["pairs"]
    widths = []
    heights = []
    aspects = []
    dots = []
    commas = []
    bars = []
    cos = []
    for p in pairs:
        i, j = p["source_id"], p["render_id"]
        c, d = left[i], right[j]
        w, h = d["width"], d["height"]
        x, y = c["width"], c["height"]
        widths.append(x / w)
        heights.append(y / h)
        aspects.append(abs(np.log((x + 0.5) / (y + 0.5) * (h + 0.5) / (w + 0.5))))
        if max(w, h) <= 6:
            dots.append(y / x)
        if w <= 6 and 6 <= h <= 14 and h > 1.5 * w:
            commas.append(y / x)
        if w > 3 * h:
            bars.append(y / x)
        u, v = [
            decode(side["component_images"][idx]).astype(float)
            for side, idx in [(a, i), (b, j)]
        ]
        cos.append(float((u * v).sum() / (np.linalg.norm(u) * np.linalg.norm(v))))
    return dict(
        visual=summarize(z)["similarity"],
        structure=m["structure"]["similarity"],
        weak=min(z),
        aspect=max(aspects),
        dot=max(dots, default=0),
        comma=min(commas, default=99),
        bar=max(bars, default=0),
        cos=min(cos),
        agreement=m["relation_agreement"] or 1.0,
    )


def attempts(a, b, m, t, gray, latex):
    if m["final_accepted"]:
        return
    target = len(b["graph"]["components"])
    delta = target - len(a["graph"]["components"])
    meta = dict(delta=delta)
    if delta:
        if abs(delta) > 2:
            return
        a, info = alternate(gray, t["upscaled"], target)
        if not a:
            return
        meta.update(info)
        m = evaluate(a, b)[2]
    if not m["success"]:
        return
    pairs = m["msn"]["pairs"]
    if not all(p["usable"] for p in pairs):
        return
    z = [p["score"] for p in pairs]
    if m["final_accepted"]:
        yield "seg", a, m, z, meta
        return
    if m["final_status"] != "review_glyph":
        return
    left, right = [{v["id"]: v for v in x["graph"]["components"]} for x in (a, b)]
    if set(latex.split()) & {"i", "j"}:
        new = z.copy()
        for k, p in enumerate(pairs):
            if z[k] >= 0.90:
                continue
            x, y = left[p["source_id"]], right[p["render_id"]]
            for u in pairs:
                q, e = left[u["source_id"]], right[u["render_id"]]
                if e["height"] <= 6 and plausible(y, e) and plausible(x, q):
                    pair = [joint(a, [x, q]), joint(b, [y, e])]
                    if all(v is not None for v in pair):
                        pr = float(predict(np.array([pair]))[0])
                        if pr >= 0.90:
                            new[k] = pr
                    break
        if summarize(new)["accepted"]:
            yield "joint", a, m, new, meta
    d = right[pairs[np.argmin(z)]["render_id"]]
    if max(d["width"], d["height"]) > 14:
        return
    batch = np.array(
        [
            [
                cv2.GaussianBlur(decode(side["component_images"][p[key]]), (3, 3), 0.65)
                for side, key in ((a, "source_id"), (b, "render_id"))
            ]
            for p in pairs
        ]
    )
    new = predict(batch).tolist()
    if summarize(new)["accepted"]:
        yield "blur", a, m, new, meta
    if delta:
        return
    other = process_image(
        {"gray": gray}, not t["upscaled"], filter_source=True, target_count=target
    )
    if len(other["graph"]["components"]) == target:
        other_m = evaluate(other, b)[2]
        if other_m["final_accepted"]:
            yield (
                "scale",
                other,
                other_m,
                [p["score"] for p in other_m["msn"]["pairs"]],
                meta,
            )


def vetoes(o, latex):
    tokens = set(latex.split())
    # Для допуска со второй попытки нужны более строгие локальные признаки.
    checks = {
        "mask_drift": o.get("area_change", 0) > 0.25,
        "lost_ink": o.get("lost", 0) > 2,
        "horizontal_stroke": o["bar"] > 0.5,
        "aspect_ratio": o["aspect"] > 1.5,
        "dot": "." in tokens and o["dot"] > 1.22,
        "comma": "," in tokens and o["comma"] < 1.4,
        "round_ambiguity": "O" in tokens,
        "joint_ambiguity": o["name"] == "joint" and "j" in tokens,
        "shape_similarity": o["cos"] < 0.30,
        "visual": o["visual"] < 0.90,
        "weak_pair": o["weak"] < 0.85,
    }
    return [key for key, v in checks.items() if v]


def recover(base, gray, latex):
    from copy import deepcopy

    from .scoring import assess_formula

    a, b, m, t = base
    if m["final_accepted"]:
        return base
    if not latex.strip():
        raise ValueError("Candidate LaTeX required for B")
    proposal = next(attempts(a, b, m, t, gray, latex), None)
    if proposal is None:
        return base
    name, s, h, z, meta = proposal
    info = dict(name=name, **meta, **diagnostics(s, b, h, z))
    blocked = vetoes(info, latex)
    record = dict(
        proposed=info,
        vetoes=blocked,
        initial_status=m["final_status"],
        initial_score=m["assessment"]["similarity"],
    )
    if blocked:
        return a, b, dict(m, retry=record), t
    h = deepcopy(h)
    check = h["msn"]
    for p, value in zip(check["pairs"], z, strict=True):
        p["raw_score"] = p["score"]
        p["score"] = value
        p["accepted"] = value >= check["threshold"]
    check["minimum"] = min(z)
    check["confirmed"] = sum(p["accepted"] for p in check["pairs"])
    check["accepted"] = check["confirmed"] == len(z)
    check["status"] = "passed" if check["accepted"] else "review"
    result = assess_formula(h, check)
    h.update(
        assessment=result,
        final_status=result["status"],
        final_accepted=result["accepted"],
        retry=record,
    )
    return (
        s,
        b,
        h,
        dict(
            t, upscaled=t["upscaled"] != (name == "scale" or meta.get("switch", False))
        ),
    )


def compare_guarded(source_path, render_path, latex):
    from time import perf_counter

    from PIL import Image

    from .pipeline import compare_images

    if not latex.strip():
        raise ValueError("Candidate LaTeX required for B")
    base = compare_images(source_path, render_path)
    start = perf_counter()
    result = base
    if not base[2]["final_accepted"]:
        with Image.open(source_path) as im:
            gray = np.array(im.convert("L"))
        result = recover(base, gray, latex)
    a, b, m, t = result
    return a, b, m, dict(t, retry_ms=(perf_counter() - start) * 1000)
