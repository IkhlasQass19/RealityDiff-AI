# 2027 roadmap

## RealityDiff AI · July–August 2027

The learned pipeline reported 0.889 pair-level F1 and 0.308 object-level F1 across eight edits of two photographs. That gap makes object matching and localization the highest-value work, with a broader benchmark needed to interpret any gain. [Existing benchmark](https://github.com/IkhlasQass19/RealityDiff-AI/blob/main/evaluation/results/coco.md)

- **July.** Expand to at least 40 labeled pairs from at least 10 source scenes using images cleared for redistribution. Include unchanged controls, lighting shifts, viewpoint changes and occlusion. Keep edits of the same scene together when splitting and measure registration, matching and localization errors.
- **August.** Evaluate one matching improvement on development scenes, such as assignment with an explicit unmatched option and geometric gating. Add a low-confidence review state and include reviewed status and evidence IDs in the HTML export. Keep the existing CPU demo usable.
- **Release gate.** Publish pair- and object-level metrics on the same untouched scenes for both profiles, with latency and representative failures. A report export must link every finding to its originating image region.

[Full 2027 portfolio calendar](https://github.com/IkhlasQass19/IkhlasQass19/blob/main/ROADMAP.md)

After the release, review issues, CI failures, and dependency updates monthly. Re-run the demo or benchmark smoke test each quarter.
