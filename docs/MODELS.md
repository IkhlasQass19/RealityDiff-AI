# Models, hardware and inference modes

The dashboard's sample uses the CPU marker detector. It recognises saturated circles, triangles and rectangles against low-chroma backgrounds. Natural scenes require the learned perception profile and a detector whose classes cover the objects of interest. The two profiles share registration, correspondence, relevance and evidence rendering.

## Learned perception

Install the base project, then select the PyTorch and torchvision builds for the host CPU or CUDA runtime. Install the remaining libraries from `requirements-models.txt` in that environment. Use one inference worker per loaded model set. Additional workers allocate additional copies. [PyTorch installation selector](https://pytorch.org/get-started/locally/)

| Component | Tested asset | Purpose and terms |
| --- | --- | --- |
| Ultralytics YOLO11n | `yolo11n.pt`, 5.6 MB | Produces COCO classes, boxes and scores. Ultralytics publishes AGPL-3.0 and commercial Enterprise licensing options. Review the publisher’s terms for the intended distribution and service. [Licensing](https://www.ultralytics.com/license) · [Release assets](https://github.com/ultralytics/assets/releases/tag/v8.3.0) |
| Segment Anything | `sam_vit_b_01ec64.pth`, 375 MB | YOLO boxes prompt the SAM ViT-B mask predictor. Meta lists Apache-2.0 for the model and separate terms for the SA-1B dataset. [Weights and license](https://github.com/facebookresearch/segment-anything#model-checkpoints) |
| OpenCLIP | `ViT-B-32`, LAION-2B s34B b79K, 605 MB | Encodes object crops. The OpenCLIP implementation has an MIT license. The selected checkpoint card lists MIT. Alternative weights may have different terms, data and intended uses. [Code license](https://github.com/mlfoundations/open_clip/blob/main/LICENSE) · [Model card](https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K) |
| Local generative VLM | `HuggingFaceTB/SmolVLM-256M-Instruct`, 513 MB | Two-image, evidence-constrained report planning. The publisher lists Apache-2.0. [Model card and limitations](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct) |
| Compatible VLM service | Operator-supplied model and endpoint | The operator chooses a vision-capable model, its license and service data-processing terms. Any image-aware service accepting the documented Chat Completions request shape can be integrated. [Example serving documentation](https://docs.vllm.ai/en/latest/serving/online_serving/) |

Checkpoint sizes use decimal MB and describe disk files. CPU performs all stages, including the neural smoke benchmark. Allow space for roughly 1.5 GB of the four weight files plus the runtime, decoded images, masks and activations. A 16 GB RAM machine is a practical starting point for a single learned worker with the local VLM. During concurrent CPU benchmarking, a process that held the learned perception stack and local VLM together was killed on a roughly 10 GB host. The shipped VLM audit stages the two computations separately. Measure actual latency and peak memory on the target input dimensions and object counts. The GPU path requires compatible PyTorch/CUDA versions. Separate `RD_DEVICE=cuda` and `RD_VLM_DEVICE=cuda` allow independent placement. No GPU timing is claimed here.

Use `python scripts/fetch_models.py --directory weights` to fetch the three perception weights from pinned sources and verify all three digests. An existing directory can be checked with `--verify-only`. The exact three files occupy 985,799,463 bytes.

Configure trusted, read-only checkpoints on the host or inside the container. Paths below are examples.

```bash
export RD_PROFILE=learned RD_DEVICE=cpu
export RD_YOLO_WEIGHTS=/models/yolo11n.pt
export RD_SAM_TYPE=vit_b RD_SAM_WEIGHTS=/models/sam_vit_b_01ec64.pth
export RD_CLIP_MODEL=ViT-B-32 RD_CLIP_WEIGHTS=/models/open_clip_model.safetensors
export RD_DETECTION_THRESHOLD=0.35 RD_MAX_DETECTIONS=64
```

The learned adapters require local files. For the evaluated release, select the YOLO 11n detector, the ViT-B SAM checkpoint, and `open_clip_model.safetensors` from the linked LAION model repository. Only load checkpoints from a trusted publisher, especially formats that can use Python serialization. Record the artifact hashes and software versions for each deployment. Restart workers when any model, threshold or path changes. The repository contains no model weights.

| Artifact | Tested SHA-256 |
| --- | --- |
| YOLO11n | `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1` |
| SAM ViT-B | `ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912` |
| OpenCLIP | `ac4f8c4b88af6d963118cbf40ad93176d092abbedfcb752601ae1866352656e6` |
| SmolVLM weights | `74dea5904032e5ae99a2e0eef5179e6ac0f1dedc3ab0c7c2a5d4d387c843203e` |

## Grounded language generation

Without a configured VLM, the renderer describes the recorded class and change type, cites the finding ID, and preserves uncertainty. The default mode requires no provider or network access. A change in appearance or position does not identify the person, event time or cause. A relevance label reflects an operator-defined rule. Comparison confidence is a heuristic score, without a calibration claim.

**Local generation.** Install `requirements-vlm.txt` alongside the platform-specific PyTorch build. Download the model and processor once into an operator-controlled directory. The following command uses the Hugging Face Hub CLI shipped with these dependencies.

```bash
python -m pip install -r requirements-vlm.txt
hf download HuggingFaceTB/SmolVLM-256M-Instruct \
  --revision d039ab0d4b9311b617e8ffec1d06c8464364aeb3 \
  --include '*.json' '*.txt' 'model.safetensors' --local-dir /models/smolvlm
export RD_VLM_MODE=local RD_VLM_LOCAL_DIR=/models/smolvlm RD_VLM_DEVICE=cpu
```

The local profile draws the finding's box on each applicable view and conditions SmolVLM on both images, the question and candidate evidence sentences. Its autoregressive decoder selects one sentence per finding through a one-token constrained choice. Available sentences can express class and change type, aligned coordinates, the confidence score, or the rule-assigned relevance. The application checks the selected evidence plan before rendering. This design evaluates constrained report composition. It does not test unrestricted captioning or independent discovery of changes. Twelve findings per local call is the computational limit. Larger ledgers, unavailable weights or invalid plans use a complete deterministic report and record the fallback mode. Inference uses only the local snapshot. [Transformers model documentation](https://huggingface.co/docs/transformers/model_doc/smolvlm)

**Compatible service.** Select `RD_VLM_MODE=compatible` and set `RD_VLM_BASE_URL` to the service base URL, for example `http://127.0.0.1:8001/v1`, and set `RD_VLM_MODEL` to its served model name. If required, provide `RD_VLM_API_KEY` as a runtime secret. Set `RD_VLM_SEND_IMAGES=1` to enable image transfer to this endpoint. Use HTTPS for transport across hosts. The adapter submits two JPEG previews with a maximum side of 768 pixels, bounding boxes, evidence labels, classification scores and the question. Select a destination whose access, residency and retention terms suit the inspection images.

The service must accept `POST /chat/completions` with multimodal message content, embedded data-URL images and JSON object response format. It proposes an ordering and the detail for each eligible evidence item. The application checks the exact IDs, change kinds, coverage, unique references, detail types and requested question focus. New claims and unknown keys invalidate the plan. Timeouts and malformed responses use the local renderer. A comparison's `explanation_mode` distinguishes template, local model, compatible service, fallback and abstention. Remote API contract tests run against a recording HTTP test transport.

## History embeddings

The default `RD_SEARCH_MODE=hash` creates normalized 512-dimensional signed word and bigram counts. A small change vocabulary aligns terms such as “moved” and “relocated”. This lexical baseline handles the prescribed demo vocabulary and has limited paraphrase coverage. For learned text retrieval set `RD_SEARCH_MODE=clip` with the local CLIP weights above. Both stored comparison text and queries use the same text encoder. The `space_id` includes its architecture, checkpoint hash and OpenCLIP library version. Each history search filters to its space. Re-embed older comparisons or use their original encoder configuration when switching spaces. The 512-dimensional index supports the specified ViT-B text models.

A CPU smoke run with the specified CLIP checkpoint produced 512 float32 values with L2 norm 1.000. The cosine similarity between “a fire extinguisher was relocated” and “a fire extinguisher moved” was 0.966. Against “a triangle was added” it was 0.554. These two comparisons exercise the learned encoder. Measuring search performance in deployment requires labelled relevant and irrelevant historical queries.
