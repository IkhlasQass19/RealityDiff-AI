"""Independent labelled scene generator. Coordinates are half-open xyxy in the reference frame."""
import argparse
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

SIZE = (384, 256)
DATA = Path(__file__).parent / "data"
SCENARIOS = ("unchanged", "lighting", "shadow", "viewpoint", "jpeg_blur", "added",
             "removed", "relocated", "modified", "mixed", "faint_addition")
PHOTO_NAMES = {"temple": "china.jpg", "garden": "flower.jpg"}
MAGENTA = (204, 65, 133)
GREEN = (32, 158, 110)
ORANGE = (223, 117, 40)
BLUE = (51, 130, 212)


@dataclass(frozen=True)
class Marker:
    identity: str
    label: str
    box: tuple[int, int, int, int]
    color: tuple[int, int, int]

    def mask(self):
        output = Image.new("L", SIZE)
        draw = ImageDraw.Draw(output)
        x, y, right, bottom = self.box
        inclusive = (x, y, right - 1, bottom - 1)
        if self.label == "rectangle":
            draw.rectangle(inclusive, fill=255)
        elif self.label == "circle":
            draw.ellipse(inclusive, fill=255)
        elif self.label == "triangle":
            draw.polygon([((x + right - 1) // 2, y), (right - 1, bottom - 1),
                          (x, bottom - 1)], fill=255)
        else:
            raise ValueError(self.label)
        return output


@dataclass
class Case:
    name: str
    source: str
    scenario: str
    before: Image.Image
    after: Image.Image
    before_objects: list[Marker]
    after_objects: list[Marker]
    # The exact map from output camera pixels back to the benchmark reference frame.
    after_to_reference: tuple[float, ...]
    # "scored", "ambiguous", or "unregisterable".
    task: str = "scored"

    @property
    def events(self):
        left = {o.identity: o for o in self.before_objects}
        right = {o.identity: o for o in self.after_objects}
        events = []
        for key in sorted(left.keys() | right.keys()):
            a, b = left.get(key), right.get(key)
            if a is None:
                kind = "added"
            elif b is None:
                kind = "removed"
            elif a.box != b.box:
                kind = "relocated"
            elif a.color != b.color:
                kind = "modified"
            else:
                continue
            events.append({"kind": kind, "identity": key, "label": (a or b).label,
                           "before_box": self.reference_box(a,"before") if a else None,
                           "after_box": self.reference_box(b,"after") if b else None})
        return events

    def reference_mask(self, obj, side):
        mask = obj.mask()
        markers = getattr(self, side+"_objects")
        for occluder in markers[markers.index(obj)+1:]:
            mask.paste(0, mask=occluder.mask())
        return mask

    def reference_box(self, obj, side):
        if isinstance(obj, Marker):
            return self.reference_mask(obj,side).getbbox()
        return obj.box  # Published box for an independently annotated COCO instance.

    def native_mask(self, obj, side):
        mask = self.reference_mask(obj,side)
        if side == "after":
            mask = mask.transform(self.after.size, Image.Transform.PERSPECTIVE, self.after_to_reference,
                                  Image.Resampling.NEAREST)
        return np.asarray(mask) > 0


@lru_cache(maxsize=12)
def background(source, seed):
    if source in PHOTO_NAMES:
        return ImageOps.fit(Image.open(DATA / PHOTO_NAMES[source]).convert("RGB"), SIZE)
    if source != "panel":
        raise ValueError(f"Unknown scene {source}")
    rng = np.random.default_rng(seed)
    w, h = SIZE
    yy, xx = np.mgrid[:h, :w]
    grain = rng.normal(0, 5, (h, w))
    floor = 91 + 26 * (xx / w) - 29 * (yy / h) + grain + 4 * np.cos(xx / 16)
    im = Image.fromarray(np.uint8(np.clip(floor, 0, 255))).convert("RGB")
    d = ImageDraw.Draw(im)
    # A calibration board with fixed fiducials, grid, edge graduations and stamped labels.
    d.rounded_rectangle((10, 10, w-11, h-11), 5, outline=(132,)*3, width=2)
    for x in range(24, w-22, 16):
        for y in range(24, h-22, 16):
            d.point((x, y), fill=(150,)*3)
        d.line((x, h-20, x, h-16 + (4 if x % 32 == 24 else 0)), fill=(164,)*3)
    for x, y in [(21, 20), (w-23, 20), (21, h-27), (w-23, h-27)]:
        d.ellipse((x-4, y-4, x+4, y+4), fill=(44,)*3, outline=(155,)*3)
        d.line((x-2, y+1, x+2, y-1), fill=(167,)*3)
    d.text((40, 14), "CALIBRATION   /   PLATE 04", fill=(190,)*3)
    d.text((w-78, h-39), "R-17  A", fill=(160,)*3)
    for i in range(52):
        x, y = int(rng.integers(24,w-25)), int(rng.integers(32,h-36))
        d.line((x, y, x+int(rng.integers(1,7)), y+int(rng.integers(-2,3))),
               fill=(int(rng.integers(68,162)),)*3)
    return im


def _render(bg, markers):
    im = bg.copy()
    for marker in markers:
        mask = marker.mask()
        im.paste(marker.color, mask=mask)
    return im


IDENTITY = (1, 0, 0, 0, 1, 0, 0, 0)
VIEW = (1.02, .032, -10, -.017, 1.025, 3, .00010, -.00008)


def make_case(source, scenario, seed=17):
    """Construct a pair, with labels fixed before inference. All scene edits occur before camera warp."""
    valid = SCENARIOS + ("ambiguous", "unregisterable", "natural_lighting", "natural_viewpoint")
    if scenario not in valid:
        raise ValueError(f"Unknown scenario {scenario}")
    base = background(source, seed)
    dx, dy = np.random.default_rng(seed).integers(-6, 7, 2).tolist()

    def marker(name, label, x, y, w, h, color):
        return Marker(name, label, (x+dx, y+dy, x+w+dx, y+h+dy), color)

    circle = marker("A", "circle", 76, 68, 44, 44, MAGENTA)
    tile = marker("B", "rectangle", 195, 79, 61, 40, GREEN)
    tri = marker("C", "triangle", 134, 158, 52, 47, ORANGE)
    extra = marker("D", "circle", 285, 151, 44, 44, BLUE)
    left = [circle, tile, tri]
    right = list(left)
    camera = IDENTITY
    task = "scored"
    if scenario == "added":
        right.append(extra)
    elif scenario == "removed":
        right.remove(tri)
    elif scenario == "relocated":
        right[0] = replace(circle, box=tuple(v + (82 if i%2==0 else 5) for i,v in enumerate(circle.box)))
    elif scenario == "modified":
        right[1] = replace(tile, color=BLUE)
    elif scenario == "mixed":
        right = [replace(circle, box=tuple(v + (13 if i%2==0 else 69) for i,v in enumerate(circle.box))),
                 tile, extra]
    elif scenario == "faint_addition":
        right.append(replace(extra, color=(139,146,151)))
    elif scenario == "ambiguous":
        task = "ambiguous"
        left = [marker("X","circle",136,99,38,38,GREEN), marker("Y","circle",211,99,38,38,GREEN)]
        right = [marker("X","circle",173,63,38,38,GREEN), marker("Y","circle",174,135,38,38,GREEN)]
    elif scenario == "unregisterable":
        task = "unregisterable"
        base = Image.new("RGB", SIZE, (112,112,112))
        left, right = [], [extra]
    elif scenario.startswith("natural_"):
        left, right = [], []
    if not scenario.startswith("natural_"):
        base = base.convert("L").convert("RGB")
    before, after = _render(base, left), _render(base, right)
    if scenario in {"viewpoint","natural_viewpoint"}:
        camera = VIEW
        after = after.transform(SIZE, Image.Transform.PERSPECTIVE, camera, Image.Resampling.BILINEAR,
                                fillcolor=(96,96,96))
    if scenario in {"lighting","natural_lighting","mixed"}:
        after = Image.fromarray(np.uint8(np.asarray(after).astype(float)*.72+10))
    if scenario == "shadow":
        y, x = np.mgrid[:SIZE[1], :SIZE[0]]
        shade = .50 + .50 / (1+np.exp(np.clip((x+y*.25-185)/7,-40,40)))
        after = Image.fromarray(np.uint8(np.asarray(after) * shade[:,:,None]))
    if scenario == "jpeg_blur":
        buf = BytesIO()
        after.filter(ImageFilter.GaussianBlur(1.2)).save(buf, format="JPEG", quality=32)
        after = Image.open(BytesIO(buf.getvalue())).convert("RGB")
    return Case(f"{source}-{scenario}-{seed}", source, scenario, before, after, left, right, camera, task)


def cases():
    for source, seed in (("panel",17), ("temple",29), ("garden",41)):
        for scenario in SCENARIOS:
            yield make_case(source, scenario, seed)
    for source in PHOTO_NAMES:
        for scenario in ("natural_lighting", "natural_viewpoint"):
            yield make_case(source, scenario, 17)
    for scenario in ("ambiguous", "unregisterable"):
        yield make_case("panel", scenario, 17)


def export(folder):
    """Materialize PNG pairs, native-camera instance masks, and a source-linked JSONL manifest."""
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for case in cases():
        dest = folder / case.name
        dest.mkdir(exist_ok=True)
        row = {"id":case.name, "source":case.source, "scenario":case.scenario, "task":case.task,
               "after_to_reference":case.after_to_reference, "events_reference_frame":case.events,
               "uncertain_identity":case.task=="ambiguous"}
        for side in ("before","after"):
            getattr(case,side).save(dest / f"{side}.png")
            objects = []
            for obj in getattr(case,side+"_objects"):
                name = f"{side}-{obj.identity}.png"
                mask = case.native_mask(obj,side)
                native = Image.fromarray(mask)
                native.save(dest/name)
                objects.append({**asdict(obj), "drawn_reference_box": obj.box,
                                "box": case.reference_box(obj,side),
                                "native_box": native.getbbox(), "native_mask": f"{case.name}/{name}"})
            row[side] = {"image":f"{case.name}/{side}.png","objects_reference_frame":objects}
        rows.append(json.dumps(row))
    (folder/"manifest.jsonl").write_text("\n".join(rows)+"\n")
    (folder/"ATTRIBUTION.md").write_text((DATA/"ATTRIBUTION.md").read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=export.__doc__)
    parser.add_argument("destination", type=Path)
    export(parser.parse_args().destination)
