"""Registration and radiometry contract tests. Also runnable with unittest."""
import json
import unittest

import numpy as np
from PIL import Image
from scipy import ndimage

from realitydiff.vision.registration import pixel_difference, register


def textured_scene(seed=14, size=(150, 210)):
    rng = np.random.default_rng(seed)
    # A textured background with enough detail at multiple spatial scales.
    a = ndimage.gaussian_filter(rng.normal(0, 1, size), 1.2)
    a = np.clip(116 + 140 * a, 25, 205).astype(np.uint8)
    return np.stack([a, np.roll(a, 1, axis=1), np.roll(a, 1, axis=0)], axis=2)


class RegistrationTests(unittest.TestCase):
    def test_translation_and_lighting(self):
        before = textured_scene()
        after = np.roll(before, (5, -9), axis=(0, 1))
        after = np.clip(after.astype(float) * .80 - 6, 0, 255).astype(np.uint8)
        after[:5] = 0
        after[:, -9:] = 0
        for backend in ("portable", "auto"):
            with self.subTest(backend=backend):
                result = register(before, after, backend=backend)
                self.assertTrue(result.reliable, result.diagnostics)
                self.assertGreater(result.valid.mean(), .85)
                self.assertFalse(result.valid[:, :6].any())
                mask, frac = pixel_difference(before, result.aligned, result.valid, compensate=True)
                self.assertLess(frac, .03)
                self.assertFalse(mask[~result.valid].any())
                self.assertGreater(pixel_difference(before, after)[1], .45)
                json.dumps(result.diagnostics, allow_nan=False)

    def test_small_perspective_warp(self):
        before = textured_scene(size=(200, 245))
        # Pillow's inverse mapping is also the desired after-to-before transform.
        coeffs = (1.02, .017, -3, -.022, .99, 2, .0001, -.00008)
        after = np.asarray(Image.fromarray(before).transform(
            (245, 200), Image.Transform.PERSPECTIVE, coeffs, Image.Resampling.BILINEAR))
        answer = register(before, after, backend="portable")
        self.assertTrue(answer.reliable, answer.diagnostics)
        self.assertGreater(answer.diagnostics["max_corner_shift_px"], 2)
        expected = np.array([[*coeffs[:3]], [*coeffs[3:6]], [*coeffs[6:], 1.]])
        for pt in ([40, 40, 1], [200, 150, 1]):
            p = expected @ pt
            q = np.array(answer.diagnostics["homography"]) @ pt
            self.assertLess(np.linalg.norm(p[:2] / p[2] - q[:2] / q[2]), 1.6)

    def test_untexture_or_disjoint_views_abstain(self):
        a = textured_scene()
        for b in (np.zeros_like(a), textured_scene(55)):
            result = register(a, b, backend="portable")
            self.assertFalse(result.reliable)
            self.assertFalse(result.valid.any())
            self.assertIsNotNone(result.diagnostics["reason"])

    def test_pixel_diff_uses_overlap_as_denominator(self):
        a = np.zeros((64, 64, 3), dtype=np.uint8)
        b = a.copy()
        b[:32] = 255
        valid = np.zeros(a.shape[:2], bool)
        valid[:, :32] = True
        mask, score = pixel_difference(a, b, valid)
        self.assertEqual(score, .5)
        self.assertEqual(mask.sum(), 32 * 32)
        self.assertEqual(pixel_difference(a, b, np.zeros_like(valid))[1], 0)

    def test_local_feature_cluster_abstains(self):
        a = np.zeros((200, 300, 3), np.uint8)
        a[70:110, 90:130] = textured_scene(size=(40, 40))
        result = register(a, np.roll(a, 3, axis=1), backend="portable")
        self.assertFalse(result.reliable)
        self.assertFalse(result.valid.any())

    def test_invalid_pair(self):
        with self.assertRaises(ValueError):
            register(textured_scene(), np.zeros((64, 64), np.uint8))
        with self.assertRaises(ValueError):
            pixel_difference(textured_scene(), textured_scene(), np.ones((9, 7), bool))


if __name__ == "__main__":
    unittest.main()
