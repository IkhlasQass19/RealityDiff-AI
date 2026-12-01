"""Run independently annotated, single-instance COCO validation scenes as controlled change pairs."""
from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from .dataset import Case, DATA, IDENTITY, VIEW


@dataclass
class Instance:
    identity: str
    label: str
    box: tuple
    polygons: list
    size: tuple
    color: tuple = ()

    def mask(self):
        image = Image.new("L", self.size)
        draw = ImageDraw.Draw(image)
        for points in self.polygons:
            draw.polygon(list(zip(points[::2],points[1::2])), fill=255)
        return image


def erase(image, obj):
    """Nearest-background texture fill around a dilated polygon and feathered seam."""
    pixels = np.asarray(image)
    mask = ndimage.binary_dilation(np.asarray(obj.mask()) != 0, iterations=5)
    nearest = ndimage.distance_transform_edt(mask, return_distances=False, return_indices=True)
    patch = ndimage.gaussian_filter(pixels[tuple(nearest)].astype(float), (3,3,0))
    alpha = ndimage.gaussian_filter(mask.astype(float), 1.2)[:,:,None]
    return Image.fromarray(np.uint8(np.clip(pixels*(1-alpha) + patch*alpha, 0, 255)))


def cases(annotation_file=None, image_dir=None, limit=2):
    """Yield four edits per eligible photo in ID order. Custom COCO polygon subsets supported."""
    path = Path(annotation_file or DATA/"coco"/"instances.json")
    folder = Path(image_dir or path.parent).resolve()
    spec = json.loads(path.read_bytes())
    names = {row["id"]:row["name"] for row in spec["categories"]}
    by_image = {}
    for ann in spec["annotations"]:
        by_image.setdefault(ann["image_id"], []).append(ann)
    count = 0
    for record in sorted(spec["images"], key=lambda row:row["id"]):
        anns = by_image.get(record["id"], [])
        if len(anns) != 1 or anns[0].get("iscrowd") or not isinstance(anns[0]["segmentation"], list):
            continue
        size = (record["width"],record["height"])
        ratio = anns[0]["area"]/(size[0]*size[1])
        if not .03 < ratio < .45 or max(size)>1280:
            continue
        source = (folder/record["file_name"]).resolve()
        if not source.is_relative_to(folder):
            raise ValueError("An annotation filename escapes the image directory")
        original = Image.open(source).convert("RGB")
        if original.size != size:
            raise ValueError(f"Annotation dimensions do not match {source.name}")
        ann = anns[0]
        x,y,w,h = ann["bbox"]
        obj = Instance(str(ann["id"]), names[ann["category_id"]],
                       (x,y,x+w,y+h),ann["segmentation"], size)
        edited = erase(original, obj)
        light = Image.fromarray(np.uint8(np.asarray(original).astype(float)*.70+12))
        view = original.transform(size, Image.Transform.PERSPECTIVE, VIEW, Image.Resampling.BILINEAR)
        for scenario, before, after, left, right, camera in [
            ("lighting",original,light,[obj],[obj],IDENTITY),
            ("viewpoint",original,view,[obj],[obj],VIEW),
            ("removed",original,edited,[obj],[],IDENTITY),
            ("added",edited,original,[],[obj],IDENTITY)
        ]:
            name = f"coco-{record['id']}"
            yield Case(f"{name}-{scenario}", name, scenario, before, after, left, right, camera)
        count += 1
        if count >= limit:
            return
    if count == 0:
        raise ValueError("No eligible non-crowd single-instance COCO photographs found")
