# Architecture and evidence model

A comparison uses the earlier capture as its coordinate system. The service publishes the normalized input, registered later view, overlap diagnostics, independent instance masks, residual map, assignments and evidence IDs. A dashboard client can re-render stored evidence without rerunning a model.

```mermaid
flowchart TD
  U["Image pair or capture IDs"] --> I["Decode and normalize"]
  I --> R["Feature correspondences and homography"]
  R --> G{"Shared view and sufficient image quality?"}
  G -->|No| A["Record abstention"]
  G -->|Yes| P["Photometric correction and pixel residual"]
  P --> D["YOLO detections"]
  D --> S["Box-prompted SAM masks"]
  S --> C["Masked CLIP embeddings"]
  C --> M["Global matching and ambiguity checks"]
  P --> E["Object-region pixel support"]
  M --> E
  E --> K["Relevance rules and evidence IDs"]
  K --> L["Grounded explanation"]
  A --> H["Comparison history"]
  L --> H
  H --> V["Viewer, questions, search and report"]
```

The CPU marker profile substitutes hue-based components, shape measurements and color embeddings for the three neural perception stages. It exercises the same inference engine, policies, persistence and UI.

## Registration and preprocessing

The service verifies image type with a decoder, enforces compressed-byte and decoded-pixel limits, applies EXIF orientation, composites transparent regions on a neutral background and strips ancillary metadata when writing canonical PNGs. It scales the first image to the configured longest side and resamples the second to the first image's grid. Original dimensions remain in the comparison. The homography accounts for this initial axis scaling. Its saved direction is `normalized after → normalized before`.

On grids with a maximum edge of 800 pixels, OpenCV extracts ORB keypoints and binary descriptors. Two-neighbor Hamming matching applies a ratio test and a mutual-nearest check. RANSAC estimates the eight degrees of freedom in the projective map. The CPU portability path uses Harris corners, normalized intensity patches, mutual matching and a reproducible four-point RANSAC estimator. The application validates inlier count and ratio, spatial hull coverage, numerical conditioning, projected corner orientation, scale, perspective and overlap. It warps a validity mask alongside the RGB image and erodes interpolation boundaries. Large discontinuities in depth can cause locally incorrect matches even when a dominant background plane fits well.

If geometric support is insufficient, the viewer shows the two views side by side and the engine withholds object conclusions. Accepted pairs undergo a coarse image-quality check based on relative Laplacian energy and extreme exposure clipping. A quality abstention retains the geometric diagnostics.

## Pixels, instances and correspondence

The baseline marks a pixel when mean absolute RGB difference exceeds 24 intensity levels. The benchmark's primary pair-level decision uses at least 1% marked pixels. The baseline uses the normalized unregistered inputs, so it includes viewpoint and illumination differences. The separate corrected residual uses only valid overlapping pixels after alignment. Robust 10th-to-90th percentile spans estimate per-channel gains, bounded to 0.5–2.0. Median residuals estimate offsets. Local shadows, reflections and spatially varying white balance can survive this correction.

YOLO supplies class, confidence and half-open `[x1, y1, x2, y2]` pixel bounds. A box prompts SAM for one mask and an estimated mask quality. The detector crop uses a neutral fill outside its mask before CLIP encodes it. Aligned views share one frame for boxes and masks. Detections with poor overlap are excluded. Each stored mask has a named asset and an origin for reconstructing the full-size boolean array. Individual mask assets preserve overlapping objects. The colored display layers use composited outlines and fills.

Same-class object pairs receive the score

\[
  s = 0.45\,v + 0.40 \exp(-2.8d/D) + 0.15\,a,
\]

where \(v\) is clipped cosine similarity, \(d\) is center displacement in pixels, \(D\) is the image diagonal, and \(a\) is the ratio of smaller to larger box area. Hungarian assignment maximizes the total benefit above the 0.49 acceptance floor. Dummy rows and columns permit either side to remain unmatched. Competing candidates within 0.055 of the selected score trigger explicit identity review. A displacement exceeding a scale-dependent tolerance can indicate relocation when appearance supports the link. Similar locations with a substantial visual or size difference can indicate possible modification. Low segmentation support also triggers review. Unmatched detections are comparisons of visible evidence and can be affected by occlusion or detector misses.

Each proposed change needs corrected pixel support inside the union of its before/after masks. Below 2% support, the engine records an ambiguous candidate and retains the originally proposed kind. The JSON policy then assigns relevance. The evidence record preserves the assignment explanation, domain-rule reason, heuristic confidence, both object IDs and both boxes where applicable. Many residual pixels can still leave the alert list empty.

## Reasoning and search

The comparison ledger is the source of factual assertions. Local SmolVLM sees annotated regions from both frames and selects among supported descriptions. A compatible external VLM can propose a structured clause plan. The validator requires eligible IDs, matching kinds, unique references, required detail and complete coverage. A deterministic renderer supplies a full report when the plan is invalid or unavailable. The stored `explanation_mode` records which path produced the summary. Queries asking for event causes or actors return an evidence limitation.

PostgreSQL stores normalized 512-dimensional vectors and uses exact cosine ranking. The search text contains the summary and recorded labels, change kinds and relevance. The learned search mode encodes queries and stored text with the same CLIP text encoder. The offline lexical mode uses a versioned signed hash of terms, bigrams and known change synonyms. Search filters by vector-space identity and can also filter by environment. This is exact retrieval over the filtered collection. Large deployments should benchmark index or partition choices on their collection.

## Persistence, deployment and API

The bundled topology has an unprivileged nginx frontend, a FastAPI inference worker, PostgreSQL with pgvector and a shared image-asset volume. SQLite uses a local database file and exact normalized dot products for development. Each upload creates ordered capture records, even when two captures share the same canonical image bytes. A comparison from existing IDs references the saved captures directly. History ordering uses UTC comparison timestamps with an ID tiebreaker.

| HTTP operation | Response or effect |
| --- | --- |
| `POST /api/comparisons` | Multipart `before`, `after`, `environment` and optional `domain`. Creates a comparison |
| `GET /api/comparisons` | Chronological history, or ranked results with `q`. Accepts `environment`, `limit` and `offset` |
| `GET /api/comparisons/{id}` | Full immutable comparison with links to evidence assets |
| `GET /api/environments/{environment}/captures` | Previously saved capture IDs, dimensions, format and available capture time |
| `POST /api/comparisons/from-captures` | JSON with `environment`, `before_id`, `after_id` and optional `domain` |
| `POST /api/comparisons/{id}/questions` | JSON question. Returns a grounded answer and matching evidence IDs |
| `GET /api/comparisons/{id}/report` | Downloadable self-contained HTML with embedded annotated images |
| `GET /api/assets/{key}` | Canonical PNG asset |
| `GET /api/health` | Database connectivity and configured perception profile |

The worker bounds memory pressure by admitting one active POST at a time. Other writes or questions receive HTTP 429 with `Retry-After`. Reads can continue. One worker owns each loaded model set. The learned frame cache is bounded by bytes and item count. The persistent result cache requires an explicit revision, ordered capture keys, domain and profile. Bump the revision after any relevant configuration change. Repeated successful POSTs intentionally produce distinct history entries. The service emits structured completion logs with comparison ID, profile, cache status and elapsed time.

Uploaded and derived images remain in private request staging until inference and embedding succeed. A transactional asset manifest controls which keys the API serves. See [storage consistency and recovery](STORAGE.md). Keep asset storage and database backups consistent. The ingest layer rejects multi-frame files, oversized images, malformed formats, extra multipart fields and invalid environment names. Client filenames never determine a storage path. Reports escape user-supplied display text. Model URLs, weights and rule paths are operator configuration. Production hosting needs an authenticated gateway and an access policy for the inspection collection.

## Implementation order

The project isolates algorithms in the order needed to diagnose failures. First inspect the raw pixel baseline and geometric fit. Next inspect detections and assignment candidates. Then inspect masks, crop embeddings and the changed-pixel support within each object. Finally inspect policy decisions, language grounding and retrieval. The evaluation ledger separately scores these stages so a good pair-level F1 cannot conceal wrong object identities.
