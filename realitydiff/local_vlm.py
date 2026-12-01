"""Local multimodal clause selection using SmolVLM's autoregressive decoder."""

import os
from functools import lru_cache
from pathlib import Path
from threading import Lock

from PIL import ImageDraw


@lru_cache(maxsize=1)
def _model():
    import torch
    from transformers import AutoProcessor, Idefics3ForConditionalGeneration

    location = Path(os.environ["RD_VLM_LOCAL_DIR"])
    if not (location / "model.safetensors").is_file():
        raise ValueError("Set RD_VLM_LOCAL_DIR to a local SmolVLM-256M-Instruct snapshot.")
    device = os.getenv("RD_VLM_DEVICE", "cpu")
    processor = AutoProcessor.from_pretrained(location, local_files_only=True, trust_remote_code=False, use_fast=False)
    processor.image_processor.do_image_splitting = False
    processor.image_processor.size = {"longest_edge": 512}
    model = Idefics3ForConditionalGeneration.from_pretrained(
        location, local_files_only=True, use_safetensors=True, torch_dtype=torch.float32, attn_implementation="sdpa",
    ).to(device).eval()
    return model, processor, device


_INFERENCE = Lock()
_DETAIL_CHOICES = ("observation", "region", "confidence", "relevance")


def _highlight(image, box):
    canvas = image.convert("RGB")
    if box is not None:
        ImageDraw.Draw(canvas).rectangle(tuple(box), outline="#ffcf43", width=max(2, canvas.width // 200))
    canvas.thumbnail((512, 512))
    return canvas


def plan(question, rows, before, after, detail, render):
    """Select an evidence-supported sentence for each finding from two marked views."""
    import torch

    if len(rows) > 12:
        raise ValueError("Local VLM is limited to twelve findings per request.")
    with _INFERENCE, torch.inference_mode():
        model, processor, device = _model()
        clauses = []
        for row in rows:
            # Candidates differ only in which evidenced detail they emphasize. If the
            # question requests one detail explicitly, use the decoder on a focused
            # choice between that sentence and the short plain observation.
            choices = (detail, "observation") if detail and detail != "observation" else _DETAIL_CHOICES
            letters = "ABCD"[:len(choices)]
            candidates = "\n".join(f"{letter}. {render(row, choice)}" for letter, choice in zip(letters, choices))
            prompt = (f"Earlier image, then later image. A yellow box marks the relevant object when detected. "
                      f"Question: {question}\nWhich evidence-based sentence best answers it?\n{candidates}\n"
                      f"Answer with one letter.")
            messages = [{"role": "user", "content": [{"type": "image"}, {"type": "image"},
                                                       {"type": "text", "text": prompt}]}]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            images = [_highlight(before, row.get("before_box")), _highlight(after, row.get("after_box"))]
            inputs = processor(text=text, images=images, return_tensors="pt").to(device)
            options = [processor.tokenizer.encode(s, add_special_tokens=False) for s in letters]
            if not all(len(ids) == 1 for ids in options):
                raise ValueError("Model tokenizer does not support one-token choices.")
            allowed = [ids[0] for ids in options]
            output = model.generate(**inputs, max_new_tokens=1, do_sample=False,
                                    prefix_allowed_tokens_fn=lambda batch, ids: allowed)
            chosen = choices[allowed.index(int(output[0, -1]))]
            clauses.append({"id": row["id"], "kind": row["kind"], "detail": chosen})
    return {"clauses": clauses}
