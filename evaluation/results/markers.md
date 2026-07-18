# MARKERS benchmark results

Measured using the **demo** profile on 37 labelled pairs. 2 additional review challenges are reported separately.

| Measurement | Precision | Recall | F1 | TP / FP / FN |
| --- | ---: | ---: | ---: | ---: |
| Object detections | 63.1% | 98.5% | 76.9% | 198 / 116 / 3 |
| Typed, localized change events | 91.3% | 87.5% | 89.4% | 21 / 2 / 3 |
| Semantic change flag per pair | 93.8% | 83.3% | 88.2% | 15 / 1 / 3 |
| Raw pixel flag per pair | 52.9% | 100.0% | 69.2% | 18 / 16 / 0 |

- Mean instance segmentation IoU on 198 matched detections was 99.2%. Across all 201 labelled instances, counting missed detections as zero, mean IoU was 97.7%.
- 93 of 93 known surviving identities were correctly linked (100.0%).
- 38 of 38 object assertions cited a record with the matching label and change type (100.0%). 21 of 38 also matched a labelled change (55.3%).
- 1 of 19 non-change pairs received a semantic change flag. 1 triggered an operational alert. The raw pixel baseline flagged 16.
- 37 of 37 scored pairs passed the registration and image-quality gates.

## Results by scenario

| Scenario | Pairs | Accepted | Semantic flags | Raw flags | Actual positive pairs | Event TP / FP / FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| added | 3 | 3 | 3 | 3 | 3 | 3 / 0 / 0 |
| faint_addition | 3 | 3 | 0 | 3 | 3 | 0 / 0 / 3 |
| jpeg_blur | 3 | 3 | 0 | 3 | 0 | 0 / 0 / 0 |
| lighting | 3 | 3 | 0 | 3 | 0 | 0 / 0 / 0 |
| mixed | 3 | 3 | 3 | 3 | 3 | 9 / 0 / 0 |
| modified | 3 | 3 | 3 | 3 | 3 | 3 / 0 / 0 |
| natural_lighting | 2 | 2 | 0 | 2 | 0 | 0 / 0 / 0 |
| natural_viewpoint | 2 | 2 | 1 | 2 | 0 | 0 / 2 / 0 |
| relocated | 3 | 3 | 3 | 3 | 3 | 3 / 0 / 0 |
| removed | 3 | 3 | 3 | 3 | 3 | 3 / 0 / 0 |
| shadow | 3 | 3 | 0 | 3 | 0 | 0 / 0 / 0 |
| unchanged | 3 | 3 | 0 | 0 | 0 | 0 / 0 / 0 |
| viewpoint | 3 | 3 | 0 | 3 | 0 | 0 / 0 / 0 |

## Review challenges

| Case | Analysis accepted | Ambiguous evidence | Operational alert |
| --- | --- | --- | --- |
| panel-ambiguous-17 | True | True | False |
| panel-unregisterable-17 | False | False | False |

## Interpretation

The marker profile recognizes isolated saturated geometric shapes. It was evaluated on a procedurally rendered board and composites of two public photographs. The faint additions stress its color threshold. The full-color natural-photo controls stress its tendency to interpret unrelated color regions as markers.

The companion JSON records individual predictions, true events, citations, execution configuration and model hashes. The two suites exercise different profiles and cannot be averaged into a field accuracy estimate. See [the benchmark protocol](../README.md) for eligibility rules, definitions and limitations.
