# RealityDiff AI

**Semantic Visual Change Intelligence Platform**

RealityDiff compares two captures of the same environment. It aligns the views, links detected objects across time, and records evidence for additions, removals, relocations and possible modifications. An operator can inspect the boxes and masks, see which domain rule generated an alert, ask about a finding and export a self-contained report.

The project runs on CPU. The bundled calibration-board example starts without downloading weights or sending images to a model provider. The learned profile runs YOLO11n, Segment Anything ViT-B and OpenCLIP. Optional SmolVLM runs locally, and a configurable service adapter supports a vision-capable Chat Completions endpoint.

## Demo

### 1. Compare the captures

This example comes from the bundled calibration-board comparison. The later capture is darker, and three objects have changed.

| Before | After |
| --- | --- |
| ![Before comparison: a pink circle, green rectangle and orange triangle on a calibration board](frontend/public/demo/before.png) | ![After comparison: the pink circle has moved, the triangle is gone and a blue circle has appeared](frontend/public/demo/after.png) |

### 2. Inspect the findings

| Object | Result | Evidence |
| --- | --- | --- |
| Pink circle | Relocated | Matched across both captures; its center moved about 70 pixels (`C01`). |
| Orange triangle | Removed | Detected in the earlier capture only (`C02`). |
| Blue circle | Added | Detected in the later capture only (`C03`). |
| Green rectangle | Unchanged | Its class, position and appearance agree across the captures. |

### 3. View the supporting masks

| Object segmentation | Pixel change mask |
| --- | --- |
| ![Colored segmentation masks for the three objects in the after capture](frontend/public/demo/after_overlay.png) | ![Change mask highlighting the circle's old and new positions, the removed triangle and the added circle](frontend/public/demo/change_mask.png) |

The segmentation view isolates detected objects. The change mask highlights changed pixels; object matching and domain rules determine the semantic findings.

### 4. Try the demo

Start the workbench using the commands below. The example opens automatically: drag the before/after divider, select findings `C01`–`C03`, and toggle **Masks** or **Pixel difference** to inspect the evidence. Choose **Export report** to save the example as a self-contained HTML report.

## Run the workbench

From the extracted project directory, start the React frontend, FastAPI service and PostgreSQL with pgvector.

```bash
docker compose up --build
```

Open **http://localhost:8080**. The initial example contains three computed findings. Drag the divider, select a finding, and toggle **Masks** or **Pixel difference**. To exercise the backend, choose **New comparison** and upload `frontend/public/demo/capture_before.png` and `capture_after.png` from the same directory. Select the general domain, save the comparison and ask “What moved?” Search for “relocated circle” in History. A new comparison can reuse captures already stored for that environment.

**CPU development without Docker** uses Python 3.12 and SQLite. The downloadable archive includes a built dashboard. From a source checkout, build it once with Node 22 using `cd frontend && npm ci && npm run build`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m uvicorn realitydiff.web:app --host 127.0.0.1 --port 8000
```

Open **http://localhost:8000**. For frontend hot reload run `npm run dev` in `frontend/` with the API listening on 8000. The API reference is available at `/docs` on the FastAPI port.

## Choose the inference profile

| Profile | Objects and appearance | Intended input |
| --- | --- | --- |
| `demo` | Color components, shape occupancy, hue descriptors and masks | Controlled colored markers on low-chroma surfaces |
| `learned` | YOLO boxes and class scores, box-prompted SAM masks, masked CLIP crop embeddings | Natural images containing classes supported by the detector |
| Local or service VLM | Chooses evidence-linked description clauses from images and verified findings | Either perception profile, with optional VLM configuration |

Fetch the weights once. The downloader verifies the pinned SHA-256 for each file. The Compose service mounts the directory read-only.

```bash
python scripts/fetch_models.py --directory weights
WITH_MODELS=true RD_PROFILE=learned RD_SEARCH_MODE=clip docker compose up --build
```

For CUDA on a compatible NVIDIA host, use `docker compose -f compose.yaml -f compose.gpu.yaml up --build` after fetching the weights. For a Python-only learned installation, activate the Python environment above and run the following from the project root.

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-models.txt
export RD_PROFILE=learned RD_DEVICE=cpu RD_SEARCH_MODE=clip
export RD_YOLO_WEIGHTS="$PWD/weights/yolo11n.pt"
export RD_SAM_WEIGHTS="$PWD/weights/sam_vit_b_01ec64.pth"
export RD_CLIP_WEIGHTS="$PWD/weights/open_clip_model.safetensors"
python -m uvicorn realitydiff.web:app --host 127.0.0.1 --port 8000
```

The default explanation renderer uses recorded observations. For local multimodal reasoning, install/download the documented SmolVLM snapshot into `weights/smolvlm`, then set `WITH_LOCAL_VLM=true RD_VLM_MODE=local` when starting Compose. For an external service set `RD_VLM_MODE=compatible`, configure the endpoint and enable image transfer explicitly. Model provenance, download commands, licenses and memory guidance are in the [model guide](docs/MODELS.md).

## What the engine measures

1. **Register the later capture.** ORB keypoints, mutual descriptor matching and RANSAC estimate a homography from the normalized after image into the before image. Inlier spread, reprojection error diagnostics, projected corners and overlap distinguish a plausible shared view from an unreliable fit.
2. **Measure pixel evidence.** A raw RGB difference provides the baseline. In the common view, robust per-channel gain and offset correct global exposure differences. Severe quality loss can withhold the comparison. Both raw and corrected difference fractions remain inspectable.
3. **Link objects.** The matching cost combines visual similarity, class, center displacement and relative size. Global assignment includes unmatched alternatives. Contested identities and weakly supported changes go to review. Masks and exclusive-end pixel boxes identify the underlying regions.
4. **Classify relevance.** The engine checks corrected pixel support inside the proposed change region. An ordered JSON policy maps a supported change to operational, cosmetic or review status. Pixel residuals alone never generate an operational alert.
5. **Explain and retain evidence.** Every object assertion cites its comparison-local finding ID. The VLM can select an emphasis or ordering. The renderer validates the plan and derives wording, coordinates and confidence from the saved evidence. History and reports retain the comparison, rule domain and model provenance.

The estimated homography assumes a dominant plane or modest camera motion. A passed alignment can still contain local parallax. Occlusions, unfamiliar classes, detector flicker and visually similar objects can generate incorrect findings. Scores are heuristics. Deployment decisions require evaluation on the target environment. This system supports human review and carries no safety-inspection certification.

## Measured benchmark

The marker regression suite has 37 scored pairs and two separate abstention challenges. The learned suite has eight controlled edits of two annotated COCO photographs. Each row compares decisions at the same unit.

| Measurement | Marker profile | Learned profile |
| --- | ---: | ---: |
| Semantic change flag F1 per image pair | 0.882 | 0.889 |
| Raw pixel flag F1 per image pair | 0.692 | 0.667 |
| Typed, localized event precision / recall / F1 | 0.913 / 0.875 / 0.894 | 0.222 / 0.500 / 0.308 |
| Object detection precision / recall | 0.631 / 0.985 | 0.353 / 0.500 |
| Mean instance IoU, counting missed objects as zero | 0.977 | 0.466 |
| Correctly linked surviving identities | 93/93 | 2/4 |
| Semantic flags on nuisance pairs | 1/19 | 1/4 |
| Raw pixel flags on the same nuisance pairs | 16/19 | 4/4 |

On the learned run, both exposure controls stayed quiet. The traffic light was confused with a bowl, and an edited hydrant scene elicited an umbrella detection. Only two of nine reported events matched the independently labelled class, change type and location. A separate CPU SmolVLM audit used ten pairs and frozen perception evidence. All 14 summary clauses cited a corresponding detection record. Nine of those clauses matched a ground-truth event. The small sample, repeated scenes and synthetic edits limit generalization. The marker suite also informed development of the marker detector. See the [benchmark protocol and source credits](evaluation/README.md), [marker metrics](evaluation/results/markers.md), [learned metrics](evaluation/results/coco.md) and [local VLM audit](evaluation/results/vlm.md).

```bash
python -m pytest -q
python -m evaluation.runner --suite markers --output /tmp/rd-marker-results
python -m evaluation.dataset generated-benchmark
# With the learned environment and weights configured
python -m evaluation.runner --suite coco --output /tmp/rd-coco-results
# With the local VLM configured, using the frozen visual evidence
python -m evaluation.vlm --output /tmp/rd-vlm.json
```

Export all 47 pairs and their native masks using `python -m scripts.bundle_pairs labelled-pairs.zip`. A [worked natural-image report](docs/example-inspection.html) includes the original machine findings and a separate evaluator note.

The evaluator stores model hashes, annotated events, predictions and raw confusion counts. Replay the masks and polygons before interpreting aggregate metrics. A larger local COCO instances file can be supplied with `--annotations`, `--images` and `--limit`.

## Rules and operations

Edit `realitydiff/config/rules.json` or set `RD_RULES_PATH` in a Python deployment. The first rule matching the kind and class wins. A policy can track a specific class such as `chair`, treat appearance-only changes as cosmetic and route unlisted classes to review. Ambiguity and low evidence scores take priority over alert rules. Restart the API after changing configuration.

| Setting | Effect |
| --- | --- |
| `RD_MAX_SIDE` | Longest side of the normalized comparison, default 1280 |
| `RD_DETECTION_THRESHOLD`, `RD_MAX_DETECTIONS` | Minimum score and hard bound on detections per input |
| `RD_SEARCH_MODE=clip` | Uses versioned CLIP text vectors for history and questions posed as search queries |
| `RD_FRAME_CACHE_MB` | Learned frame evidence cache budget per worker |
| `RD_CACHE_REVISION` | Opts into persistent pair-result reuse. Change the revision after changing models, thresholds, policies or inference code |
| `REALITYDIFF_DATA_DIR`, `DATABASE_URL` | Canonical image storage and database selection. An unset database URL uses SQLite |
| `RD_DB_PASSWORD`, `RD_PORT` | Compose database credential and loopback web port |

The deployment is a single trusted workspace. Compose exposes only a loopback browser endpoint. For shared deployments, place authentication, authorization, TLS and request-rate limits at the gateway. Use a generated hex database password on initial provisioning. Persist and back up the database and images together. The SQLite path targets one host. PostgreSQL workers require shared durable asset storage. Date ordering uses the comparison write time. A capture may also carry a validated EXIF timestamp.

Release verification exercised all 53 Python tests, including the real neural checkpoint and PostgreSQL integrations, along with the React production build and Chromium end-to-end test. The default and GPU Compose files passed configuration validation. Container execution and CUDA inference were not exercised in the build environment.

CI runs pytest against a disposable pgvector service and builds the UI and containers. Release tags exercise the composed application and publish the tested default-profile images to GitHub Container Registry. Run a neural integration test with `RD_RUN_LEARNED_SMOKE=1` after setting the model paths. For browser integration tests, install Chromium with `npx playwright install chromium` and run `npm run test:e2e` in `frontend/` with the Python environment active.

## Project map

| Path | Contents |
| --- | --- |
| `realitydiff/vision/`, `engine.py`, `rules.py` | Registration, detection, segmentation, embeddings, matching and relevance |
| `realitydiff/reasoning.py`, `local_vlm.py`, `search.py` | Evidence planning, grounded Q&A and searchable vectors |
| `realitydiff/api.py`, `ingest.py`, `storage.py` | HTTP interface, image validation, assets, history and reports |
| `frontend/` | React, TypeScript, built dashboard, example data and browser tests |
| `evaluation/` | Public data, attribution, labelled transformations, scoring code and measured results |
| `tests/`, `.github/workflows/` | Unit and integration coverage, CI and release workflows |
| `docs/` | [Architecture](docs/ARCHITECTURE.md), [storage and recovery](docs/STORAGE.md), [models and licenses](docs/MODELS.md) |
