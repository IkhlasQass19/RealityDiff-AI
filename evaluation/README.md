# Benchmark protocol

This benchmark measures changes visible in two captures of the same coordinate system. It includes two separate tracks. The learned track uses independent public COCO labels. The marker track supplies controlled perturbations, exact identity labels, known geometry and adverse cases.

## Reproduce

From the project root with the base Python requirements installed:

```sh
python -m evaluation.runner --suite markers
python -m evaluation.dataset ./generated-benchmark
pytest -q tests/test_evaluation.py
```

The first command runs the full application engine and writes `evaluation/results/markers.{json,md}`. The second exports the 39 before/after pairs, native-frame PNG instance masks, and a JSONL manifest with known identities, reference-frame boxes, source, camera map and changes. The `ambiguous` case has two visually interchangeable markers. Its internal generator identities are arbitrary and excluded from identity-based scoring.

For the learned track, install the model dependencies and set the local YOLO, SAM and CLIP checkpoint paths described in the project README. Use the same model configuration and CPU thread count recorded in the results JSON to reproduce the reference run. The distributed COCO scene files need no additional downloads.

```sh
OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 python -m evaluation.runner --suite coco
```

To evaluate more locally licensed COCO validation images, provide an official instances JSON and the folder of matching JPEGs. This adapter selects the first eligible single-instance, non-crowd polygon-labelled scenes in ascending image-ID order (instance area 3–45% of frame, maximum side at most 1280 px). The initial subset was selected for one urban traffic light and one fire hydrant with CC BY source licenses, prior to any model outputs. Check the image license for each additional scene. Custom runs should use their own output directory.

```sh
python -m evaluation.runner --suite coco --annotations /datasets/coco/annotations/instances_val2017.json --images /datasets/coco/val2017 --limit 25 --output ./local-results
```

## Labels and inputs

| Suite | Sources | Positive conditions | Negative conditions |
| --- | --- | --- | --- |
| Markers | One procedurally rendered calibration surface, two grayscale photo backgrounds. Seeds 17, 29 and 41. | Addition, removal, relocation with partial occlusion, recoloring, combined addition/removal/relocation under exposure shift, and a faint addition | Identical pair, exposure shift, localized soft shadow, mild projective viewpoint change, combined blur and JPEG compression |
| Full-color controls, included in markers | The same two public photographs, with no inserted markers | None | Exposure and viewpoint transformations can create spurious shape detections |
| COCO | Two single-instance, natural-color urban photographs. Original COCO categories, boxes and segmentation polygons. | Remove one annotated instance with a dilated polygon texture fill, then reverse that pair to create an addition | Exposure reduction and projective viewpoint perturbation |

The generator defines identities and semantic edits before the models run. Instance masks use geometric primitives for markers and rasterized COCO polygons for natural objects. The benchmark subtracts overlaid objects from masks to handle partial occlusion. No model-proposed masks or boxes are used to produce ground truth. All scores refer to the visible shared reference frame. COCO segmentation polygons use Pillow rasterization, which can differ by a few edge pixels from the COCO API. See [source credits and licenses](data/ATTRIBUTION.md).

## Metrics

* **Detection precision and recall.** Associate predicted detections to ground-truth instances of the same class with bounding-box IoU at least 0.5. The assignment maximizes the number of qualifying one-to-one pairs, then overlap. Scores count both frames of every scored comparison, including the repeatedly used originals. Output boxes and masks come directly from the comparison API engine after its registration and shared-field-of-view filtering. An abstention returns zero detections.
* **Change-event precision, recall and F1.** A hit must have the correct label, change type, and IoU at least 0.5 on every applicable side. A relocation therefore needs both boxes. Returned ambiguous assignments count as no definitive claim. True events without qualifying predictions are false negatives. A single-object addition flagged as the wrong category scores zero hits.
* **Pair-level flags.** The raw baseline flags a pair when at least 1% of unregistered pixels exceed a mean absolute RGB difference of 24 intensity units. The semantic flag requires at least one definitive object event, including a potential modification. Pair F1 treats each pair as a binary change/no-change decision independent of object identity. A policy-defined operational alert is counted separately. Ground-truth relevance depends on the deployment domain, so the benchmark does not claim policy accuracy. Both methods use exactly the same scored pairs. Abstentions produce no semantic flag and are reported via coverage.
* **Segmentation IoU.** Reconstruct the full predicted mask from the returned mask crop and its reference-frame origin. Report mean IoU over matched instances and mean IoU over all annotated instances with misses scored as zero. False positives affect detection precision.
* **Object matching accuracy.** Number of true surviving identities linked to the correct before and after detections divided by all surviving identities. Both detections must meet the class and localization threshold. Unresolved and missing links count as misses.
* **Explanation groundedness.** Each object assertion must cite a unique evidence ID and name its label and exact change type. Visual correctness additionally requires that the cited event match an independently annotated change. The visual check is a strict positive-event metric. Ambiguity descriptions earn evidence credit and receive no positive-event credit. Non-event status sentences are outside these denominators. Citation coverage, pair recall and review outcomes are reported separately. This evaluator does not measure fluency, every free-form clause or general VLM understanding.
* **Robustness and coverage.** Counts are broken down by source and nuisance condition in the JSON. Rejected registration or image quality leaves the pair in the aggregate denominator. Two auxiliary synthetic challenges, symmetric identity ambiguity and textureless misregistration, lack a determinate object attribution. Report their review outcomes separately from both methods’ binary metrics.

## Interpreting the runs

[Marker benchmark results](results/markers.md) · [Learned COCO benchmark results](results/coco.md)

The number of independent environments is small. Scores reuse images across transformations and reverse the same synthetic object deletion. Inpainting can trigger new detections. The CPU marker profile targets saturated geometric markers, and the learned model uses its COCO vocabulary. These are development regression fixtures with known nuisance transformations. They do not estimate performance on a deployment site's capture schedule, extreme lighting, weather, parallax, unobserved regions, long-term drift or novel object categories. A larger external collection of independently labelled temporal pairs is needed for that estimate. No safety certification or empirical confidence calibration was performed.

## Development history

The marker scenes were available during development. An initial run exposed merged adjacent color regions and missed appearance changes. Separating hue modes and measuring color changes improved event F1 on these same images, while extra natural-color fragments reduced detection precision. The comparison below is an in-sample engineering regression measurement. The frozen results JSON describes the second run.

| Marker implementation on the same 37 scored pairs | Detection precision / recall | Event TP / FP / FN | Typed event F1 | Semantic pair F1 |
| --- | --- | --- | ---: | ---: |
| Initial marker implementation | 71.9% / 95.5% | 15 / 8 / 9 | 63.8% | 77.4% |
| Revised color handling | 63.1% / 98.5% | 21 / 2 / 3 | 89.4% | 88.2% |

The two COCO images and their labels were selected before the learned model ran. Neither image constitutes independent evidence of generalization to an entire city, industry or scene class. The weights may have seen visually similar training examples.

## What the explanation scores count

The default explanation renderer produced the recorded text in these two reference runs. The marker run contains 38 cited assertions. Fifteen explicitly express ambiguity. Of the remaining 23 definitive assertions, 21 correspond to a correctly localized and classified edit. The engine also emitted 18 no-change summaries. Fifteen correspond to unchanged scenes, while three overlook the faint marker additions. In the COCO run, 2 of 9 definitive assertions match the independent labels and all three no-change summaries correspond to unchanged scenes. These counts come from the per-case `predicted`, `explanation` and `truth` fields in the frozen JSON files.

The final reference runs use the same revisions of the engine, perception modules, matcher and scoring code. Their corresponding source hashes are recorded in both JSON files.

## Pixel threshold sensitivity

The headline baseline uses a fixed 1% changed-area threshold in both suites. Re-thresholding the same per-case `raw_fraction` values gives the following pair-level F1 scores. Larger thresholds miss several small edits.

| Minimum changed area | Marker F1 | COCO F1 |
| --- | ---: | ---: |
| 0.5% | 0.692 | 0.667 |
| 1% | 0.692 | 0.667 |
| 2% | 0.419 | 0.667 |
| 5% | 0.171 | 0.667 |
| 10% | 0.125 | 0.400 |

The [local vision-language model audit](results/vlm.md) grades multimodal summaries and question answering against fixed ledgers from these same runs.
