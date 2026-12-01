"""Export every benchmark pair, its annotations and native-camera masks into one usable ZIP."""
import argparse
import hashlib
import io
import json
import zipfile
from itertools import chain
from pathlib import Path

from PIL import Image

from evaluation import coco, dataset


def bundle(output):
    members = set()
    rows = []
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        def store_image(image, group):
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
            data = buffer.getvalue()
            key = group + "/" + hashlib.sha256(data).hexdigest() + ".png"
            if key not in members:
                archive.writestr(key, data)
                members.add(key)
            return key

        records = chain((("markers", c) for c in dataset.cases()), (("coco", c) for c in coco.cases()))
        for suite, case in records:
            row = {"id": case.name, "suite": suite, "source": case.source, "scenario": case.scenario,
                   "task": case.task, "after_to_reference": case.after_to_reference, "events": case.events}
            for side in ("before", "after"):
                frame = getattr(case, side)
                objects = []
                for obj in getattr(case, side + "_objects"):
                    mask = Image.fromarray(case.native_mask(obj, side))
                    objects.append({"identity": obj.identity, "class": obj.label,
                                    "reference_box": case.reference_box(obj, side), "native_box": mask.getbbox(),
                                    "native_mask": store_image(mask, "masks")})
                row[side] = {"image": store_image(frame, "images"), "dimensions": frame.size, "objects": objects}
            rows.append(row)
        archive.writestr("manifest.jsonl", "".join(json.dumps(row) + "\n" for row in rows))
        archive.write(dataset.DATA / "ATTRIBUTION.md", "ATTRIBUTION.md")
        archive.writestr("README.txt", """RealityDiff AI labelled image pairs

manifest.jsonl contains one JSON object per pair. Open the PNG listed in before.image and after.image.
Each object has its class, stable identity, reference and native-camera boxes, and a native-camera binary PNG mask.
Values of true or white denote foreground. Boxes use half-open [left, top, right, bottom] pixel coordinates.
The eight after_to_reference coefficients describe a Pillow perspective transform from camera to reference.
Events and reference_box use the earlier frame. Shared images and masks appear once under their SHA-256 key.
The 47 pairs include 37 scored marker pairs, 2 separate ambiguity/registration challenges, and 8 controlled COCO pairs.
A challenge's latent identity and changes are excluded from quantitative event scoring. The 8 COCO pairs reuse two photographs.
See ATTRIBUTION.md for credits and derivative-image terms. The project contains the generator, scorers, and predictions.
""")
    return len(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(f"Wrote {bundle(args.output)} labelled pairs to {args.output}")
