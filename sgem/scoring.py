"""Оценка визуального и структурного сходства формул после успешного совмещения графов."""

from statistics import fmean

FORMULA_THRESHOLD = 0.88
WEAKEST_WEIGHT = 0.20


def summarize(scores, threshold=FORMULA_THRESHOLD):
    if not 0 <= threshold <= 1 or any(not 0 <= s <= 1 for s in scores):
        raise ValueError("Scores and threshold must be between zero and one")
    if not scores:
        return dict(
            similarity=None,
            mean=None,
            minimum=None,
            threshold=threshold,
            weakest_weight=WEAKEST_WEIGHT,
            conflicts=0,
            status="review_graph",
            accepted=False,
        )
    mean, minimum = fmean(scores), min(scores)
    # Одна подмена влияет на оценку даже в длинном выражении.
    similarity = mean - WEAKEST_WEIGHT * (mean - minimum)
    accepted = similarity >= threshold
    status = "accepted" if accepted else "review_glyph"
    return dict(
        similarity=similarity,
        mean=mean,
        minimum=minimum,
        threshold=threshold,
        weakest_weight=WEAKEST_WEIGHT,
        conflicts=sum(s < threshold for s in scores),
        status=status,
        accepted=accepted,
    )


def assess_formula(matching, glyph, threshold=FORMULA_THRESHOLD):
    pairs = glyph["pairs"] if matching["success"] else []
    if len(pairs) != len(matching.get("pairs", pairs)) and matching["success"]:
        raise ValueError("Every assigned pair must be scored")
    result = summarize([p["score"] for p in pairs], threshold)
    for p in pairs:
        p["similarity"] = p["score"]
        p["conflict"] = p["score"] < threshold
    if any(not p.get("usable", True) for p in pairs):
        result.update(status="review_glyph", accepted=False)
    structure = matching.get("structure") if pairs else None
    visual = result["similarity"]
    spatial = structure["similarity"] if structure is not None else None
    result.update(visual_similarity=visual, structural_similarity=spatial)
    if spatial is not None:
        result["similarity"] = min(visual, spatial)
        if spatial < threshold:
            result["status"] = (
                "review_structure" if result["accepted"] else "review_both"
            )
            result["accepted"] = False
    return result
