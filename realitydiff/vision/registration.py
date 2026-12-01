"""Align a temporal RGB pair on the before-image grid and quantify pixel change.

All point coordinates are (x, y) at pixel centres. H maps after to before.
A failed registration returns an empty overlap mask; callers must abstain.
"""
from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.distance import cdist


@dataclass
class Registration:
    aligned: np.ndarray
    valid: np.ndarray
    reliable: bool
    diagnostics: dict


def _check_pair(before, after):
    if (before.ndim != 3 or before.shape[-1] != 3 or before.shape != after.shape
            or before.dtype != np.uint8 or after.dtype != np.uint8):
        raise ValueError("Expected two equally sized uint8 RGB images")


def _gray(rgb):
    return np.asarray(Image.fromarray(rgb).convert("L"))


def _features(gray):
    """Harris corners with nonmaximum suppression and normalized local patches."""
    lum = gray.astype(np.float32)
    gx = ndimage.sobel(lum, axis=1)
    gy = ndimage.sobel(lum, axis=0)
    xx, yy, xy = (ndimage.gaussian_filter(z, 1.4) for z in (gx * gx, gy * gy, gx * gy))
    response = xx * yy - xy ** 2 - 0.045 * (xx + yy) ** 2
    radius = 7
    response[:radius] = response[-radius:] = 0
    response[:, :radius] = response[:, -radius:] = 0
    peaks = (response == ndimage.maximum_filter(response, 7)) & (response > 1)
    ys, xs = np.nonzero(peaks)
    keep = np.argsort(response[ys, xs], kind="stable")[-400:]
    xs, ys = xs[keep], ys[keep]
    offsets = np.arange(-6, 7, 2)
    patches = lum[ys[:, None, None] + offsets[None, :, None],
                  xs[:, None, None] + offsets[None, None, :]].reshape(len(keep), 49)
    patches -= patches.mean(axis=1, keepdims=True)
    patches /= np.maximum(np.linalg.norm(patches, axis=1, keepdims=True), 1)
    return np.column_stack([xs, ys]).astype(float), patches


def _portable_matches(before, after):
    src, a = _features(after)
    dst, b = _features(before)
    if min(len(src), len(dst)) < 2:
        return np.empty((0, 2)), np.empty((0, 2))
    distances = cdist(a, b, "sqeuclidean")
    best = np.argmin(distances, axis=1)
    first_two = np.partition(distances, 1, axis=1)[:, :2]
    rows = np.arange(len(src))
    # Distances are squared here, including the nearest-neighbour ratio.
    keep = (np.argmin(distances, axis=0)[best] == rows) & (first_two[:, 0] < 0.82 ** 2 * first_two[:, 1])
    return src[keep], dst[best[keep]]


def _orb_matches(cv2, before, after):
    orb = cv2.ORB_create(nfeatures=1800, fastThreshold=12, edgeThreshold=12)
    src, a = orb.detectAndCompute(after, None)
    dst, b = orb.detectAndCompute(before, None)
    if a is None or b is None or min(len(a), len(b)) < 2:
        return np.empty((0, 2)), np.empty((0, 2))
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    reverse = {m.queryIdx: m.trainIdx for m in matcher.match(b, a)}
    pairs = [m for m, n in matcher.knnMatch(a, b, k=2)
             if m.distance < 0.78 * n.distance and reverse[m.trainIdx] == m.queryIdx]
    return (np.array([src[m.queryIdx].pt for m in pairs]).reshape(-1, 2),
            np.array([dst[m.trainIdx].pt for m in pairs]).reshape(-1, 2))


def _project(points, h):
    xyw = np.column_stack([points, np.ones(len(points))]) @ h.T
    with np.errstate(invalid="ignore", divide="ignore"):
        return xyw[:, :2] / xyw[:, 2:]


def _fit_h(src, dst):
    """Normalized least squares with h33 fixed to one in centered coordinates."""
    def normalize(points):
        centre = points.mean(axis=0)
        scale = max(np.linalg.norm(points - centre, axis=1).mean(), 1e-8)
        matrix = np.array([[1, 0, -centre[0]], [0, 1, -centre[1]], [0, 0, scale]]) / scale
        return (points - centre) / scale, matrix

    s, t_src = normalize(src)
    d, t_dst = normalize(dst)
    design = np.zeros((len(src), 2, 8))
    design[:, 0, :2] = design[:, 1, 3:5] = s
    design[:, 0, 2] = design[:, 1, 5] = 1
    design[:, :, 6:] = -d[:, :, None] * s[:, None, :]
    try:
        coef, _, rank, _ = np.linalg.lstsq(design.reshape(-1, 8), d.ravel(), rcond=None)
        if rank < 8:
            return None
        h = np.linalg.solve(t_dst, np.append(coef, 1).reshape(3, 3) @ t_src)
    except np.linalg.LinAlgError:
        return None
    return h / h[2, 2] if abs(h[2, 2]) > 1e-8 else None


def _ransac(src, dst, tolerance):
    """Four-point projective samples, with translation as a low-variance first candidate."""
    best = np.zeros(len(src), dtype=bool)
    rng = np.random.default_rng(7319)
    limit = 300
    step = 0
    while step < limit:
        if step == 0:
            h = np.eye(3)
            h[:2, 2] = np.median(dst - src, axis=0)
        else:
            subset = rng.choice(len(src), 4, replace=False)
            h = _fit_h(src[subset], dst[subset])
        step += 1
        if h is None:
            continue
        errors = np.linalg.norm(_project(src, h) - dst, axis=1)
        inliers = errors < tolerance
        if inliers.sum() > best.sum():
            best = inliers
            # Probability of seeing at least one all-inlier sample > 0.999.
            miss = max(1e-8, 1 - best.mean() ** 4)
            if miss < 1:
                limit = min(limit, max(12, int(np.ceil(np.log(0.001) / np.log(miss)))))
    return _fit_h(src[best], dst[best]) if best.sum() >= 4 else None


def _hull_fraction(points, area):
    try:
        return float(ConvexHull(points).volume / area)
    except QhullError:
        return 0.0


def _warp(rgb, h):
    height, width = rgb.shape[:2]
    # Pillow samples at pixel centres offset by 0.5 from its origin.
    half = np.array([[1, 0, .5], [0, 1, .5], [0, 0, 1]])
    inverse = half @ np.linalg.inv(h) @ np.linalg.inv(half)
    coeffs = (inverse / inverse[2, 2]).ravel()[:8]
    transform = (width, height), Image.Transform.PERSPECTIVE, coeffs
    warped = Image.fromarray(rgb).transform(*transform, resample=Image.Resampling.BILINEAR)
    valid = Image.new("L", (width, height), 255).transform(*transform)
    # Exclude interpolation footprints straddling the source or target boundary.
    return np.asarray(warped), ndimage.binary_erosion(np.asarray(valid) > 0)


def register(before, after, *, backend="auto"):
    """Estimate a planar homography and abstain when matches or geometry are weak.

    backend='auto' prefers OpenCV, otherwise uses SciPy/Pillow. Either backend
    reports support, reprojection error, overlap, and camera displacement.
    """
    _check_pair(before, after)
    if backend not in {"auto", "portable", "opencv"}:
        raise ValueError("Unknown registration backend")
    cv2 = None
    if backend != "portable":
        try:
            import cv2
        except ImportError:
            if backend == "opencv":
                raise
    height, width = before.shape[:2]
    info = {"method": "ORB + RANSAC" if cv2 is not None else "Harris patches + RANSAC",
            "homography_direction": "after_to_before", "homography": None,
            "reliable": False, "matches": 0, "inliers": 0, "inlier_ratio": 0.0,
            "feature_coverage": 0.0, "overlap": 0.0, "median_error_px": None}

    def failed(reason):
        info["reason"] = reason
        return Registration(after, np.zeros((height, width), dtype=bool), False, info)

    if min(height, width) < 32:
        return failed("image_too_small")
    # Bound feature extraction and descriptor matching on large normalized frames.
    scale = min(1, 800 / max(height, width))
    small_size = (round(width * scale), round(height * scale))
    if min(small_size) < 24:
        return failed("image_aspect_ratio")
    gray = [_gray(im) if scale == 1 else np.asarray(Image.fromarray(_gray(im)).resize(
        small_size, Image.Resampling.LANCZOS)) for im in (before, after)]
    tolerance = 2.8
    src, dst = (_orb_matches(cv2, *gray) if cv2 is not None else _portable_matches(*gray))
    info["matches"] = len(src)
    if len(src) < 8:
        return failed("insufficient_matches")
    if cv2 is not None:
        h, _ = cv2.findHomography(src, dst, cv2.RANSAC, tolerance)
    else:
        h = _ransac(src, dst, tolerance)
    if h is None or not np.isfinite(h).all() or np.linalg.cond(h) > 1e8:
        return failed("degenerate_homography")
    errors = np.linalg.norm(_project(src, h) - dst, axis=1)
    inliers = errors < tolerance
    n = int(inliers.sum())
    info.update(inliers=n, inlier_ratio=float(inliers.mean()))
    if n < 8 or inliers.mean() < 0.40:
        return failed("weak_consensus")
    area = small_size[0] * small_size[1]
    coverage = min(_hull_fraction(src[inliers], area), _hull_fraction(dst[inliers], area))
    info.update(feature_coverage=coverage, median_error_px=float(np.median(errors[inliers]) / scale))
    if coverage < 0.045:
        return failed("localized_features")
    sx, sy = small_size[0] / width, small_size[1] / height
    transform = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]])
    h = np.linalg.solve(transform, h @ transform)
    if abs(h[2, 2]) < 1e-8:
        return failed("singular_projection")
    h /= h[2, 2]
    corners = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], float)
    denom = corners @ h[2, :2] + 1
    if denom.min() < 0.45 or denom.max() > 2.2:
        return failed("excessive_perspective")
    mapped = _project(corners, h)
    edges = np.roll(mapped, -1, axis=0) - mapped
    next_edges = np.roll(edges, -1, axis=0)
    turns = edges[:, 0] * next_edges[:, 1] - edges[:, 1] * next_edges[:, 0]
    side_scale = np.linalg.norm(edges, axis=1) / [width - 1, height - 1, width - 1, height - 1]
    if np.any(turns <= 0) or side_scale.min() < 0.55 or side_scale.max() > 1.8:
        return failed("implausible_viewpoint")
    aligned, valid = _warp(after, h)
    overlap = float(valid.mean())
    info.update(overlap=overlap, homography=h.tolist(),
                max_corner_shift_px=float(np.linalg.norm(mapped - corners, axis=1).max()),
                perspective_denominator_range=float(np.ptp(denom)))
    if overlap < 0.55:
        return failed("insufficient_overlap")
    info.update(reliable=True, reason="accepted")
    return Registration(aligned, valid, True, info)


def compensate_exposure(before, after, valid):
    """Fit robust channel gains and offsets using only registered overlapping pixels."""
    if not np.any(valid):
        return after.copy()
    ref, test = before.astype(np.float32), after.astype(np.float32)
    flat_idx = np.flatnonzero(valid)
    sample = flat_idx[::max(1, len(flat_idx) // 65000)]
    a = ref.reshape(-1, 3)[sample]
    b = test.reshape(-1, 3)[sample]
    a_span = np.ptp(np.percentile(a, (10, 90), axis=0), axis=0)
    b_span = np.ptp(np.percentile(b, (10, 90), axis=0), axis=0)
    gain = np.clip(np.divide(a_span, b_span, out=np.ones(3), where=b_span >= 8), 0.5, 2)
    offset = np.median(a - b * gain, axis=0)
    return np.clip(test * gain.astype(np.float32) + offset.astype(np.float32), 0, 255).round().astype(np.uint8)


def pixel_difference(before, after, valid=None, compensate=False):
    """Threshold mean absolute RGB difference > 24/255 within valid overlap.

    Optionally estimate a global per-channel affine exposure correction using
    robust quantiles and median residuals. Returns a boolean mask and the
    fraction of valid pixels changed. An empty overlap has fraction zero.
    """
    _check_pair(before, after)
    if valid is None:
        valid = np.ones(before.shape[:2], dtype=bool)
    valid = np.asarray(valid, dtype=bool)
    if valid.shape != before.shape[:2]:
        raise ValueError("Invalid overlap mask shape")
    if not valid.any():
        return valid.copy(), 0.0
    test = compensate_exposure(before, after, valid) if compensate else after
    diff = np.abs(before.astype(np.int16) - test.astype(np.int16))
    mask = (np.sum(diff, axis=2, dtype=np.int16) > 3 * 24) & valid
    return mask, float(mask.sum() / valid.sum())
