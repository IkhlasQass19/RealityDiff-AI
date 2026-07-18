# Local VLM evidence audit

SmolVLM-256M-Instruct generated constrained report plans for nine of ten pairs and answered “Which objects changed?” on those same nine pairs. The lighting-only pair had no object findings and used the no-change template. All 18 of these general-purpose model plans passed validation. The CPU run took 87.46 seconds, including model loading, reconstructing the aligned views, and scoring the reports.

| Summary assertion metric | Marker edits | COCO edits | Combined |
| --- | ---: | ---: | ---: |
| Image pairs | 6 | 4 | 10 |
| Independently labelled events | 7 | 4 | 11 |
| Assertions with valid evidence ID, class and kind | 7/7 | 7/7 | 14/14 |
| Assertions matched to a labelled class, kind and location | 7/7 | 2/7 | 9/14 (64.3%) |
| Labelled events recovered by cited assertions | 7/7 | 2/4 | 9/11 (81.8%) |

The QA answers had the same counts under the same checks. They reuse the images and evidence, so each answer is paired with its summary. These counts describe one fixed question. Three additional, separately scored questions exercised finding-level QA on the mixed pair. The coordinate and confidence questions each returned the correct cited record. SmolVLM selected a plain observation on both questions, so the validator used the deterministic renderer to supply the requested field. The question about who removed the triangle produced a cause/actor abstention without a model call. All three probes returned the expected evidence ID sets. Their replies and actual rendering modes are recorded in the JSON.

In COCO image 15272, the detector labelled parts of the traffic light as bowls. The resulting clauses cited valid regions but named the wrong class. In image 15746, the system correctly described the fire-hydrant edits and also reported spurious umbrella changes. A valid citation establishes which detection produced a statement. It cannot establish that the detection itself was correct.

## Method

The input comprises six fixed synthetic conditions at panel seed 17 (lighting, addition, removal, relocation, modification and a mixed edit), plus every add/remove edit of both bundled COCO photos. The script reads the frozen marker and COCO perception runs, verifies their image and policy hashes, reconstructs the aligned views, and re-applies each record's domain relevance. This staged run allows the CPU VLM to be measured without keeping all four neural models in memory simultaneously.

For each finding, two images with the relevant bounds highlighted and a set of admissible evidence sentences enter the local multimodal model. Its autoregressive decoder selects a sentence via a constrained letter token. The validator links that choice to the existing finding. The metrics check same-sentence ID, class and event kind, then independently require a one-to-one class-and-kind match with box IoU of at least 0.50 in every applicable view. This audit exercises a constrained generator with two source photographs, synthetic edits, and a single question. A general-purpose captioning or VQA benchmark would require additional input variation and human judgements of open-ended answers.

## Reproduce

Set up the local model and base runtime as described in [the model guide](../../docs/MODELS.md). Install OpenCV to reproduce the registration backend recorded by the input runs. Use the included benchmark ledgers or regenerate them first.

```bash
RD_VLM_MODE=local RD_VLM_DEVICE=cpu RD_VLM_LOCAL_DIR=/models/smolvlm \
  python -m evaluation.vlm --output evaluation/results/vlm.json
```

The [machine-readable result](vlm.json) contains the exact HF revision, weight digest, library versions, frozen ledger digests, all ten summaries and answers, and the per-case assertion counts.
