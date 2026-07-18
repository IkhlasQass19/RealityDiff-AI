# COCO benchmark results

Measured using the **learned** profile on 8 labelled pairs. 0 additional review challenges are reported separately.

| Measurement | Precision | Recall | F1 | TP / FP / FN |
| --- | ---: | ---: | ---: | ---: |
| Object detections | 35.3% | 50.0% | 41.4% | 6 / 11 / 6 |
| Typed, localized change events | 22.2% | 50.0% | 30.8% | 2 / 7 / 2 |
| Semantic change flag per pair | 80.0% | 100.0% | 88.9% | 4 / 1 / 0 |
| Raw pixel flag per pair | 50.0% | 100.0% | 66.7% | 4 / 4 / 0 |

- Mean instance segmentation IoU on 6 matched detections was 93.2%. Across all 12 labelled instances, counting missed detections as zero, mean IoU was 46.6%.
- 2 of 4 known surviving identities were correctly linked (50.0%).
- 9 of 9 object assertions cited a record with the matching label and change type (100.0%). 2 of 9 also matched a labelled change (22.2%).
- 1 of 4 non-change pairs received a semantic change flag. 0 triggered an operational alert. The raw pixel baseline flagged 4.
- 8 of 8 scored pairs passed the registration and image-quality gates.

## Results by scenario

| Scenario | Pairs | Accepted | Semantic flags | Raw flags | Actual positive pairs | Event TP / FP / FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| added | 2 | 2 | 2 | 2 | 2 | 1 / 3 / 1 |
| lighting | 2 | 2 | 0 | 2 | 0 | 0 / 0 / 0 |
| removed | 2 | 2 | 2 | 2 | 2 | 1 / 2 / 1 |
| viewpoint | 2 | 2 | 1 | 2 | 0 | 0 / 2 / 0 |

## Interpretation

This is a small COCO sanity check using controlled edits, with repeated measurements of the same two scenes. A pair-level true positive may have the wrong object class. The typed event and visual-grounding rows measure that distinction. Erasing a polygon creates synthesis artifacts. Inverse edits reverse the direction of the same evidence.

The companion JSON records individual predictions, true events, citations, execution configuration and model hashes. The two suites exercise different profiles and cannot be averaged into a field accuracy estimate. See [the benchmark protocol](../README.md) for eligibility rules, definitions and limitations.
