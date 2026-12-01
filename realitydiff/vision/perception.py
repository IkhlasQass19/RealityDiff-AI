"""Object perception profiles. Images are H×W×3 RGB uint8; boxes use exclusive ends."""

from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
from hashlib import blake2b
import os
from pathlib import Path
from threading import Lock, RLock
from typing import Protocol

import numpy as np
from PIL import Image
from scipy import ndimage


@dataclass
class Detection:
    label: str
    box: tuple[int, int, int, int]
    confidence: float
    mask: np.ndarray
    embedding: np.ndarray
    chroma: np.ndarray | None = None
    mask_quality: float = 1.0


class Perceptor(Protocol):
    def infer(self, rgb: np.ndarray) -> list[Detection]: ...


def _validate_rgb(rgb):
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 1:
        raise ValueError("Perception expects a nonempty H×W×3 RGB uint8 image.")


def _unit(vector):
    vector = np.asarray(vector, dtype=np.float32)
    return vector / max(float(np.linalg.norm(vector)), 1e-8)


def _chroma(pixels):
    """Direction of foreground channel differences, insensitive to neutral gain/offset."""
    if not len(pixels):
        return None
    sample = pixels[::max(1, len(pixels) // 2048)].astype(np.float32)
    colour = np.median(sample, axis=0)
    if np.ptp(colour) < 20:
        return None
    return _unit(colour - colour.min())


class MarkerPerceptor:
    """Closed-domain detector for isolated, solid, brightly coloured geometric markers."""

    def __init__(self, threshold, limit):
        self.threshold = threshold
        self.limit = limit

    def infer(self, rgb):
        _validate_rgb(rgb)
        peak = rgb.max(axis=2)
        spread = peak - rgb.min(axis=2)
        foreground = (spread >= 28) & (spread >= .27 * peak)
        if not foreground.any():
            return []

        result = []
        for region in self._colour_regions(rgb, foreground):
            for obj in self._components(rgb, region):
                result.append(obj)
                if len(result) > self.limit:
                    raise ValueError("Marker count exceeds RD_MAX_DETECTIONS. Use a smaller inspection region.")
        return sorted(result, key=lambda obj: (obj.box[1], obj.box[0]))

    @staticmethod
    def _colour_regions(rgb, foreground):
        # Locate modes on a circular hue histogram. Adaptive centres avoid a
        # fixed red/0° bin seam splitting a single marker under JPEG noise.
        r, g, b = rgb[foreground].astype(np.float32).T
        angles = np.arctan2(np.sqrt(3.) * (g - b), 2 * r - g - b)
        bins = np.rint(angles * (72 / (2 * np.pi))).astype(np.int32) % 72
        histogram = np.bincount(bins, minlength=72).astype(np.float32)
        smooth = ndimage.gaussian_filter1d(histogram, sigma=2., mode="wrap")
        maxima = ndimage.maximum_filter1d(smooth, size=11, mode="wrap")
        peaks = np.flatnonzero((smooth == maxima) & (smooth > 0))
        # Equal plateaus represent one mode. Keep distinct, well-separated peaks.
        centres = []
        for idx in peaks[np.argsort(-smooth[peaks], kind="stable")]:
            if all(min(abs(idx - other), 72 - abs(idx - other)) >= 6 for other in centres):
                centres.append(idx)
        if len(centres) <= 1:
            yield foreground
            return
        delta = abs(np.arange(72)[:, None] - np.array(centres))
        nearest = np.minimum(delta, 72 - delta).argmin(axis=1)
        groups = np.full(foreground.shape, -1, dtype=np.int8)
        groups[foreground] = nearest[bins]
        for idx in range(len(centres)):
            yield groups == idx

    def _components(self, rgb, region):
        labels, _ = ndimage.label(region, structure=np.ones((3, 3), dtype=bool))
        minimum_area = max(24, int(0.00012 * region.size))
        areas = np.bincount(labels.ravel())
        eligible = np.flatnonzero(areas[1:] >= minimum_area) + 1
        if not len(eligible):
            return
        # Avoid building a Python slice object for every noisy foreground speck.
        palette = np.zeros(len(areas), dtype=np.int32)
        palette[eligible] = np.arange(1, len(eligible) + 1)
        labels = palette[labels]
        objects = ndimage.find_objects(labels)
        for idx, (ys, xs) in enumerate(objects, start=1):
            local = labels[ys, xs] == idx
            height, width = local.shape
            if min(height, width) < 5:
                continue
            fill_ratio = float(areas[eligible[idx - 1]]) / (height * width)
            # Upright triangles occupy half their bounding rectangle, ellipses π/4.
            classes = {"triangle": .52, "circle": np.pi / 4, "rectangle": 1.0}
            label = min(classes, key=lambda name: abs(classes[name] - fill_ratio))
            error = abs(classes[label] - fill_ratio)
            confidence = max(0., 1. - 2.8 * error)
            if error > .16 or confidence < self.threshold:
                continue
            chroma = _chroma(rgb[ys, xs][local])
            if chroma is None:
                continue
            mask = np.zeros(region.shape, dtype=bool)
            mask[ys, xs] = local
            box = (xs.start, ys.start, xs.stop, ys.stop)
            # Unit-length projection onto the opponent-colour plane measures
            # hue angle independently of neutral lighting and saturation.
            hue = _unit(chroma - chroma.mean())
            yield Detection(label, box, confidence, mask, chroma, hue)


def _weight_path(key):
    value = os.getenv(key)
    if not value or not Path(value).is_file():
        raise RuntimeError(f"Set {key} to a trusted local checkpoint file.")
    return str(Path(value).resolve())


class YoloDetector:
    def __init__(self, weights, device, threshold, limit):
        from ultralytics import YOLO

        self.model = YOLO(weights, task="detect")
        self.device = device
        self.threshold = threshold
        self.limit = limit

    def boxes(self, rgb):
        # PIL carries an explicit RGB colour space into Ultralytics.
        result = self.model.predict(source=Image.fromarray(rgb), conf=self.threshold,
                                    device=self.device, max_det=self.limit + 1, verbose=False)[0]
        if len(result.boxes) > self.limit:
            raise ValueError("Detection count exceeds RD_MAX_DETECTIONS. Use a smaller inspection region.")
        height, width = rgb.shape[:2]
        boxes = result.boxes.xyxy.cpu().numpy()
        for coords, cls, conf in zip(boxes, result.boxes.cls.tolist(), result.boxes.conf.tolist()):
            x1, y1 = np.floor(coords[:2]).astype(int)
            x2, y2 = np.ceil(coords[2:]).astype(int)
            box = (max(0, int(x1)), max(0, int(y1)), min(width, int(x2)), min(height, int(y2)))
            if box[2] > box[0] and box[3] > box[1]:
                yield str(result.names[int(cls)]), box, float(conf)


class SamSegmenter:
    def __init__(self, weights, architecture, device):
        from segment_anything import SamPredictor, sam_model_registry

        model = sam_model_registry[architecture](checkpoint=weights).to(device).eval()
        self.predictor = SamPredictor(model)

    def masks(self, rgb, boxes):
        self.predictor.set_image(np.ascontiguousarray(rgb), image_format="RGB")
        try:
            for _, box, _ in boxes:
                masks, qualities, _ = self.predictor.predict(
                    box=np.asarray(box, np.float32), multimask_output=False,
                )
                mask = np.asarray(masks[0], dtype=bool)
                quality = float(np.clip(qualities[0], 0., 1.)) if mask.any() else 0.
                yield mask, quality
        finally:
            self.predictor.reset_image()


class ClipEncoder:
    def __init__(self, weights, architecture, device):
        import open_clip
        import torch

        self.torch = torch
        self.device = device
        self.model, _, self.transform = open_clip.create_model_and_transforms(
            architecture, pretrained=weights, device=device,
        )
        self.model.eval()
        self.tokenizer = open_clip.get_tokenizer(architecture)

    def images(self, crops):
        features = []
        with self.torch.inference_mode():
            for pos in range(0, len(crops), 8):
                batch = self.torch.stack(crops[pos:pos + 8]).to(self.device)
                vectors = self.model.encode_image(batch).float().cpu().numpy()
                features.extend(_unit(v) for v in vectors)
        return features

    def text(self, query):
        with self.torch.inference_mode():
            tokens = self.tokenizer([query]).to(self.device)
            return _unit(self.model.encode_text(tokens)[0].float().cpu().numpy())


class FrameCache:
    """A worker-local LRU. The owner serializes access with its inference lock."""

    def __init__(self, budget_bytes):
        self.budget_bytes = budget_bytes
        self.size = 0
        self.frames = OrderedDict()

    def key(self, rgb):
        if self.budget_bytes == 0:
            return None
        return (rgb.shape[:2], blake2b(np.ascontiguousarray(rgb), digest_size=20).digest())

    def get(self, key):
        if key not in self.frames:
            return None
        self.frames.move_to_end(key)
        _, rows = self.frames[key]
        height, width = key[0]
        result = []
        for label, box, score, bits, vector, chroma, quality in rows:
            mask = np.unpackbits(bits, count=height * width).reshape(height, width).view(bool)
            result.append(Detection(label, box, score, mask, vector.copy(),
                                    None if chroma is None else chroma.copy(), quality))
        return result

    def put(self, key, objects):
        if key is None or key in self.frames:
            return
        # Estimate payload plus per-entry overhead before allocating a compressed copy.
        size = 256
        for obj in objects:
            size += 512 + len(obj.label.encode()) + (obj.mask.size + 7) // 8 + obj.embedding.nbytes
            if obj.chroma is not None:
                size += obj.chroma.nbytes
        if size > self.budget_bytes:
            return
        while self.frames and (self.size + size > self.budget_bytes or len(self.frames) >= 64):
            _, (removed_size, _) = self.frames.popitem(last=False)
            self.size -= removed_size
        rows = [(obj.label, obj.box, obj.confidence, np.packbits(obj.mask), obj.embedding.copy(),
                 None if obj.chroma is None else obj.chroma.copy(), obj.mask_quality) for obj in objects]
        self.frames[key] = (size, rows)
        self.size += size


_model_load_lock = RLock()


def get_clip_encoder(weights: str, architecture: str, device: str) -> ClipEncoder:
    path = Path(weights)
    if not path.is_file():
        raise RuntimeError("Set RD_CLIP_WEIGHTS to a trusted local checkpoint file.")
    with _model_load_lock:
        return _load_clip(str(path.resolve()), architecture, device)


_load_clip = lru_cache(maxsize=1)(ClipEncoder)


class LearnedPerceptor:
    def __init__(self, threshold, limit):
        yolo, sam, clip = (_weight_path("RD_" + key + "_WEIGHTS") for key in ("YOLO", "SAM", "CLIP"))
        device = os.getenv("RD_DEVICE", "cpu")
        sam_type = os.getenv("RD_SAM_TYPE", "vit_b")
        clip_type = os.getenv("RD_CLIP_MODEL", "ViT-B-32")
        if sam_type not in {"vit_b", "vit_l", "vit_h"}:
            raise ValueError("RD_SAM_TYPE must match a vit_b, vit_l or vit_h checkpoint.")
        if clip_type not in {"ViT-B-32", "ViT-B-32-quickgelu", "ViT-B-16", "ViT-L-14"}:
            raise ValueError("Choose a supported local ViT architecture for RD_CLIP_MODEL.")
        try:
            import torch
            self.torch = torch
            self.detector = YoloDetector(yolo, device, threshold, limit)
            self.segmenter = SamSegmenter(sam, sam_type, device)
            self.encoder = get_clip_encoder(clip, clip_type, device)
        except ImportError as exc:
            raise RuntimeError("Install requirements-models.txt for the learned profile.") from exc
        # YOLO and SAM predictors both retain input-dependent state during a forward pass.
        self.lock = Lock()
        cache_mb = int(os.getenv("RD_FRAME_CACHE_MB", "32"))
        if not 0 <= cache_mb <= 256:
            raise ValueError("RD_FRAME_CACHE_MB must be between 0 and 256.")
        self.cache = FrameCache(cache_mb * 1024 ** 2)

    def infer(self, rgb):
        _validate_rgb(rgb)
        with self.lock, self.torch.inference_mode():
            key = self.cache.key(rgb)
            cached = self.cache.get(key)
            if cached is not None:
                return cached
            result = self._infer(rgb)
            self.cache.put(key, result)
            return result

    def _infer(self, rgb):
        boxes = list(self.detector.boxes(rgb))
        if not boxes:
            return []
        segments = list(self.segmenter.masks(rgb, boxes))
        metadata, crops = [], []
        for (label, box, score), (mask, quality) in zip(boxes, segments, strict=True):
            x1, y1, x2, y2 = box
            region = rgb[y1:y2, x1:x2]
            inside = mask[y1:y2, x1:x2]
            chroma = _chroma(region[inside])
            if inside.any():
                region = np.where(inside[:, :, None], region, np.uint8(127))
            else:
                quality = 0.
            crops.append(self.encoder.transform(Image.fromarray(region)))
            metadata.append((label, box, score, mask, chroma, quality))
        vectors = self.encoder.images(crops)
        return [
            Detection(label, box, score, mask, vector, chroma, quality)
            for (label, box, score, mask, chroma, quality), vector in zip(metadata, vectors, strict=True)
        ]

    def encode_text(self, query):
        with self.lock:
            return self.encoder.text(query)


def get_perceptor(profile: str) -> Perceptor:
    """Construct once per worker. Restart the process after changing model configuration."""
    # lru_cache allows duplicate concurrent computations during the first cache miss.
    with _model_load_lock:
        return _load_perceptor(profile)


@lru_cache(maxsize=2)
def _load_perceptor(profile: str) -> Perceptor:
    threshold = float(os.getenv("RD_DETECTION_THRESHOLD", ".35"))
    limit = int(os.getenv("RD_MAX_DETECTIONS", "64"))
    if not 0 <= threshold <= 1 or not 1 <= limit <= 128:
        raise ValueError("Detection threshold must be in [0, 1] and maximum count in [1, 128].")
    if profile == "demo":
        return MarkerPerceptor(threshold, limit)
    if profile == "learned":
        return LearnedPerceptor(threshold, limit)
    raise ValueError("Unknown perception profile. Choose demo or learned.")
