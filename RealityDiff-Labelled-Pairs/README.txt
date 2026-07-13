RealityDiff AI labelled image pairs

manifest.jsonl contains one JSON object per pair. Open the PNG listed in before.image and after.image.
Each object has its class, stable identity, reference and native-camera boxes, and a native-camera binary PNG mask.
Values of true or white denote foreground. Boxes use half-open [left, top, right, bottom] pixel coordinates.
The eight after_to_reference coefficients describe a Pillow perspective transform from camera to reference.
Events and reference_box use the earlier frame. Shared images and masks appear once under their SHA-256 key.
The 47 pairs include 37 scored marker pairs, 2 separate ambiguity/registration challenges, and 8 controlled COCO pairs.
A challenge's latent identity and changes are excluded from quantitative event scoring. The 8 COCO pairs reuse two photographs.
See ATTRIBUTION.md for credits and derivative-image terms. The project contains the generator, scorers, and predictions.
