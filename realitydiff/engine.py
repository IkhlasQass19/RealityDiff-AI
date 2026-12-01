"""Compose registration, appearance correction, object evidence, and domain rules."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage

from . import __version__, reasoning
from .rules import classify, load_policies
from .vision.matching import match
from .vision.perception import get_perceptor
from .vision.registration import compensate_exposure, pixel_difference, register

COLORS = {"added": (61, 221, 164), "removed": (242, 113, 93), "relocated": (78, 177, 244),
          "modified": (209, 142, 235), "ambiguous": (245, 188, 72), "unchanged": (132, 168, 170)}


def _frames(before, after, maximum):
    before = ImageOps.exif_transpose(before).convert("RGB")
    after = ImageOps.exif_transpose(after).convert("RGB")
    before.thumbnail((maximum, maximum), Image.Resampling.LANCZOS)
    width, height = before.size
    # This preliminary scale establishes two equal grids. The projective fit absorbs
    # different axis scales. H maps this normalized second grid to the first.
    second = after.resize((width, height), Image.Resampling.LANCZOS) if after.size != before.size else after
    return np.array(before), np.array(second)


def _overlap_objects(objects, valid):
    # Erode only the registration boundary, including a margin for partial detections.
    inner = ndimage.binary_erosion(valid, iterations=2)
    result = []
    for obj in objects:
        x1, y1, x2, y2 = obj.box
        region = obj.mask[y1:y2, x1:x2]
        support = region if region.any() else np.ones_like(region, dtype=bool)
        if np.mean(inner[y1:y2, x1:x2][support]) >= .97:
            result.append(obj)
    return result


def _detections(side, objects, assets):
    records = []
    for i, obj in enumerate(objects, start=1):
        identifier = f"{side[0].upper()}{i:02d}"
        record = {"id": identifier, "label": obj.label, "box": list(obj.box),
                  "confidence": round(float(obj.confidence), 4), "mask_quality": round(float(obj.mask_quality), 4),
                  "mask_pixels": int(np.count_nonzero(obj.mask)), "mask": None}
        if record["mask_pixels"]:
            # Keep independent masks, even where two objects overlap.
            rows, cols = np.nonzero(obj.mask)
            x, y = int(cols.min()), int(rows.min())
            patch = obj.mask[y:int(rows.max()) + 1, x:int(cols.max()) + 1]
            name = f"{side}_mask_{identifier}"
            assets[name] = Image.fromarray(patch)
            record["mask"] = {"asset": name, "origin": [x, y]}
        records.append(record)
    return records


def _overlay(objects, events, side, size):
    layer = np.zeros((*size, 4), dtype=np.uint8)
    kinds = {event[side]: event["kind"] for event in events if event[side] is not None}
    for i, obj in enumerate(objects):
        kind = kinds.get(i, "unchanged")
        layer[obj.mask] = (*COLORS[kind], 66 if kind == "unchanged" else 106)
        boundary = obj.mask ^ ndimage.binary_erosion(obj.mask)
        layer[boundary] = (*COLORS[kind], 225)
    return Image.fromarray(layer)


def _quality(first, aligned, valid):
    """Screen extreme relative sharpness loss or one-sided exposure clipping."""
    values = []
    for rgb in (first, aligned):
        gray = np.asarray(Image.fromarray(rgb).convert("L"), dtype=np.float32)
        sharpness = float(np.mean(np.square(ndimage.laplace(gray)[valid])))
        clipped = float(np.mean((gray[valid] < 4) | (gray[valid] > 251)))
        values.append((sharpness, clipped))
    (a, p), (b, q) = values
    severe_blur = min(a, b) < 10 and max(a, b) > 80 and min(a, b) / max(a, b) < .025
    severe_clipping = max(p, q) > .65 and abs(p - q) > .45
    return {"reliable": not (severe_blur or severe_clipping),
            "laplacian_energy": [round(a, 2), round(b, 2)],
            "clipped_fraction": [round(p, 4), round(q, 4)]}


def _pixel_support(events, left, right, residual, valid):
    for event in events:
        if event["kind"] in {"ambiguous", "unchanged"}:
            continue
        region = np.zeros_like(valid)
        for key, detections in (("before", left), ("after", right)):
            index = event[key]
            if index is not None:
                region |= detections[index].mask
        region &= valid
        fraction = float(residual[region].mean()) if region.any() else 0.
        event["changed_pixel_fraction"] = round(fraction, 4)
        if fraction < .02:
            event.update(proposed_kind=event["kind"], kind="ambiguous", confidence=min(event["confidence"], .49),
                         reason="The object assignment suggests a change, but its region has little aligned pixel support.")


class Engine:
    def __init__(self, profile=None):
        self.profile = profile or os.getenv("RD_PROFILE", "demo")
        self.maximum = int(os.getenv("RD_MAX_SIDE", "1280"))
        if not 64 <= self.maximum <= 2048:
            raise ValueError("RD_MAX_SIDE must be between 64 and 2048.")
        self.policies = load_policies(os.getenv("RD_RULES_PATH"))
        self.perceptor = get_perceptor(self.profile)

    def compare(self, before: Image.Image, after: Image.Image, domain: str = "general"):
        if domain not in self.policies:
            raise ValueError("Unknown relevance domain.")
        first, second = _frames(before, after, self.maximum)
        reg = register(first, second)
        height, width = first.shape[:2]
        _, raw_fraction = pixel_difference(first, second)
        residual = np.zeros((height, width), dtype=bool)
        corrected_fraction = None
        a, b, events, warnings = [], [], [], []
        quality = _quality(first, reg.aligned, reg.valid) if reg.reliable else None
        if reg.reliable and quality["reliable"]:
            status = "compared"
            corrected = compensate_exposure(first, reg.aligned, reg.valid)
            residual, corrected_fraction = pixel_difference(first, corrected, reg.valid)
            left, right = self.perceptor.infer(first), self.perceptor.infer(corrected)
            a, b = _overlap_objects(left, reg.valid), _overlap_objects(right, reg.valid)
            excluded = len(left) + len(right) - len(a) - len(b)
            if excluded:
                warnings.append(f"Excluded {excluded} detections near or outside the shared field of view.")
            events = match(a, b, (height, width))
            _pixel_support(events, a, b, residual, reg.valid)
        elif reg.reliable:
            status = "insufficient_quality"
            warnings.append("Extreme differences in sharpness or exposure limit the available evidence.")
        else:
            status = "unaligned"
            warnings.append("Registration failed. Shared object locations and change status are undetermined.")
        if self.profile == "demo":
            warnings.append("The CPU marker profile recognizes isolated colored circles, triangles, and rectangles.")
        assets = {"before": Image.fromarray(first), "after": Image.fromarray(reg.aligned)}
        metadata = {"before": _detections("before", a, assets), "after": _detections("after", b, assets)}
        changes = []
        for event in events:
            if event["kind"] == "unchanged":
                continue
            i, j = event["before"], event["after"]
            label = (a[i] if i is not None else b[j]).label
            level, policy_reason = classify(self.policies[domain], event["kind"], label, event["confidence"])
            change = {**event, "id": f"C{len(changes)+1:02d}", "label": label,
                      "relevance": level, "rule_reason": policy_reason,
                      "before_box": list(a[i].box) if i is not None else None,
                      "after_box": list(b[j].box) if j is not None else None,
                      "before_id": metadata["before"][i]["id"] if i is not None else None,
                      "after_id": metadata["after"][j]["id"] if j is not None else None}
            changes.append(change)
        if corrected_fraction is not None and corrected_fraction > .12 and not changes:
            warnings.append("Substantial pixel differences remain outside confirmed object changes.")
        layer = np.zeros((height, width, 4), dtype=np.uint8)
        layer[residual] = (253, 169, 64, 150)
        assets.update(change_mask=Image.fromarray(layer),
                      before_overlay=_overlay(a, events, "before", (height, width)),
                      after_overlay=_overlay(b, events, "after", (height, width)))
        payload = {"schema_version": 1, "engine_version": __version__, "profile": self.profile,
                   "domain": domain, "analysis_status": status, "image_quality": quality, "width": width, "height": height, "alignment": reg.diagnostics,
                   "input_dimensions": {"before": list(before.size), "after": list(after.size)},
                   "detections": metadata, "matches": events, "changes": changes, "warnings": warnings,
                   "pixels": {"raw_fraction": raw_fraction, "corrected_fraction": corrected_fraction},
                   "alerts": [c["id"] for c in changes if c["relevance"] == "operational"],
                   "models": {key: Path(value).name for key in ("RD_YOLO_WEIGHTS", "RD_SAM_WEIGHTS", "RD_CLIP_WEIGHTS")
                              if self.profile == "learned" and (value := os.getenv(key))}}
        payload["summary"], payload["explanation_mode"] = reasoning.summarize_with_provenance(
            payload, before=assets["before"], after=assets["after"])
        return payload, assets
