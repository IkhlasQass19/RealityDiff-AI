"""Class-gated assignment with unassigned alternatives, appearance and geometric evidence."""

import math
from typing import Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from .perception import Detection


MIN_SCORE = .49
AMBIGUITY_MARGIN = .055
APPEARANCE_AGREEMENT = .73


def _geometry(obj):
    x1, y1, x2, y2 = obj.box
    return np.array([(x1 + x2) / 2., (y1 + y2) / 2.]), max(1, (x2 - x1) * (y2 - y1))


def _cosine(a, b):
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.clip(np.dot(a, b) / max(float(denom), 1e-8), 0., 1.))


def _pair_measures(left, right, diagonal):
    p, a = _geometry(left)
    q, b = _geometry(right)
    distance = float(np.linalg.norm(p - q))
    visual = _cosine(left.embedding, right.embedding)
    scale = min(a, b) / max(a, b)
    near = math.exp(-2.8 * distance / diagonal)
    score = .45 * visual + .40 * near + .15 * scale
    return score, distance, scale, visual


def _record(kind, i, j, confidence, reason):
    return {"kind": kind, "before": i, "after": j,
            "confidence": round(float(np.clip(confidence, 0., 1.)), 3), "reason": reason}


def _describe(left, right, i, j, measures, diagonal, contested):
    score, distance, scale, visual = measures
    confidence = score * math.sqrt(left.confidence * right.confidence)
    if contested:
        return _record("ambiguous", i, j, min(confidence, .49),
                       "Another same-class region has similar assignment evidence.")
    if min(left.mask_quality, right.mask_quality) < .45:
        return _record("ambiguous", i, j, min(confidence, .49),
                       "The segmentation has low support for this correspondence.")
    box = left.box
    movement_limit = max(3., .022 * diagonal, .18 * min(box[2] - box[0], box[3] - box[1]))
    if distance > movement_limit:
        if visual < APPEARANCE_AGREEMENT:
            return _record("ambiguous", i, j, min(confidence, .49),
                           f"Centres differ by {distance:.1f} px and crop similarity is {visual:.2f}. "
                           "The evidence is insufficient to identify the displaced object.")
        return _record("relocated", i, j, confidence,
                       f"Registered centres differ by {distance:.1f} px. Same-class crop similarity is {visual:.2f}.")
    colour_shift = (left.chroma is not None and right.chroma is not None
                    and _cosine(left.chroma, right.chroma) < .83)
    if colour_shift or scale < .65 or visual < APPEARANCE_AGREEMENT:
        change = "foreground colour" if colour_shift else "box area" if scale < .65 else "crop embedding"
        return _record("modified", i, j, confidence,
                       f"The same-class regions coincide spatially but their {change} differs.")
    return _record("unchanged", i, j, confidence, "Class, location and appearance agree within tolerance.")


def match(before: Sequence[Detection], after: Sequence[Detection], shape: tuple[int, int]) -> list[dict]:
    """Compare objects already expressed in the same registered coordinate system.

    Dummy rows/columns let each side remain unmatched. A fixed class gate and a
    minimum score prevent a complete Hungarian assignment from forcing weak pairs.
    Scores are evidence heuristics, rather than calibrated posterior probabilities.
    """
    n, m = len(before), len(after)
    diagonal = math.hypot(*shape)
    if min(shape) <= 0:
        raise ValueError("Image dimensions must be positive.")
    scores = np.full((n, m), -1.)
    measures = {}
    for i, left in enumerate(before):
        for j, right in enumerate(after):
            if left.label == right.label:
                values = _pair_measures(left, right, diagonal)
                measures[i, j] = values
                scores[i, j] = values[0]
    benefit = np.zeros((n + m, n + m))
    benefit[:n, :m] = scores - MIN_SCORE
    rows, cols = linear_sum_assignment(benefit, maximize=True)
    paired = [(int(i), int(j)) for i, j in zip(rows, cols)
              if i < n and j < m and scores[i, j] > MIN_SCORE]
    used_before, used_after = set(), set()
    review_before, review_after = set(), set()
    records = []
    for i, j in paired:
        used_before.add(i)
        used_after.add(j)
        near_score = max(MIN_SCORE, scores[i, j] - AMBIGUITY_MARGIN)
        alternate_before = set(np.flatnonzero(scores[:, j] >= near_score)) - {i}
        alternate_after = set(np.flatnonzero(scores[i] >= near_score)) - {j}
        review_before.update(alternate_before)
        review_after.update(alternate_after)
        records.append(_describe(before[i], after[j], i, j, measures[i, j], diagonal,
                                 bool(alternate_before or alternate_after)))
    for i, obj in enumerate(before):
        if i not in used_before:
            if i in review_before or obj.mask_quality < .45:
                records.append(_record("ambiguous", i, None, min(obj.confidence, .49),
                                       "The prior region has competing identity or weak segmentation evidence."))
            else:
                records.append(_record("removed", i, None, obj.confidence,
                                       "No supported corresponding detection in the later common view."))
    for j, obj in enumerate(after):
        if j not in used_after:
            if j in review_after or obj.mask_quality < .45:
                records.append(_record("ambiguous", None, j, min(obj.confidence, .49),
                                       "The later region has competing identity or weak segmentation evidence."))
            else:
                records.append(_record("added", None, j, obj.confidence,
                                       "No supported corresponding detection in the earlier common view."))
    return records
