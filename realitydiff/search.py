"""Versioned sentence vectors for comparison history. Restart on a configuration change."""

import hashlib
import os
import re
from functools import lru_cache
from importlib import metadata
from pathlib import Path

import numpy as np


DIMENSION = 512
HASH_SPACE = "change-vocabulary-blake2b-512-v1"
STOP = set("a an and are at be by for from has in is of on or the to was were with what which".split())
SYNONYMS = {
    "addition": "added", "additions": "added", "appeared": "added", "new": "added",
    "removal": "removed", "removals": "removed", "disappeared": "removed", "missing": "removed",
    "move": "relocated", "moved": "relocated", "relocation": "relocated", "shifted": "relocated",
    "modification": "modified", "altered": "modified", "uncertain": "ambiguous",
    "circles": "circle", "triangles": "triangle", "rectangles": "rectangle",
}


@lru_cache(maxsize=1)
def _clip_config():
    model = os.getenv("RD_CLIP_MODEL", "ViT-B-32")
    if model not in {"ViT-B-32", "ViT-B-32-quickgelu", "ViT-B-16"}:
        raise ValueError("RD_SEARCH_MODE=clip requires a supported 512-dimensional ViT-B architecture.")
    weights = Path(os.getenv("RD_CLIP_WEIGHTS", "")).resolve()
    if not weights.is_file():
        raise RuntimeError("RD_SEARCH_MODE=clip requires a local RD_CLIP_WEIGHTS file.")
    with weights.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    try:
        version = metadata.version("open_clip_torch")
    except metadata.PackageNotFoundError as exc:
        raise RuntimeError("Install requirements-models.txt for CLIP text retrieval.") from exc
    return model, str(weights), f"openclip:{version}:{model}:{digest}:text-v1"


def space_id() -> str:
    """Persistent compatibility key. Only rank records from this embedding space."""
    mode = os.getenv("RD_SEARCH_MODE", "hash")
    if mode == "hash":
        return HASH_SPACE
    if mode == "clip":
        return _clip_config()[2]
    raise ValueError("RD_SEARCH_MODE must be hash or clip.")


def encode(text: str) -> np.ndarray:
    if space_id() == HASH_SPACE:
        tokens = [SYNONYMS.get(t, t) for t in re.findall(r"[^\W_]+", text.casefold()) if t not in STOP]
        features = tokens + [a + " " + b for a, b in zip(tokens, tokens[1:])]
        vector = np.zeros(DIMENSION, dtype=np.float32)
        for term in features or ["<empty>"]:
            digest = hashlib.blake2b(term.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "little") % DIMENSION
            vector[bucket] += 1.0 if digest[-1] & 1 else -1.0
    else:
        from .vision.perception import get_clip_encoder

        model, weights, _ = _clip_config()
        encoder = get_clip_encoder(weights, model, os.getenv("RD_DEVICE", "cpu"))
        vector = np.asarray(encoder.text(text), dtype=np.float32)
    norm = float(np.linalg.norm(vector))
    if vector.shape != (DIMENSION,) or not np.isfinite(norm) or norm == 0:
        # A theoretically possible complete signed-hash collision still needs a valid vector.
        if space_id() == HASH_SPACE:
            vector[0] = 1.0
            return vector
        raise ValueError("The configured text encoder returned an invalid 512-dimensional vector.")
    return vector / norm
