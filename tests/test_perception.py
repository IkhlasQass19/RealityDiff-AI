import os
from pathlib import Path
from unittest import TestCase, mock, skipUnless

import numpy as np
from PIL import Image, ImageDraw

from realitydiff.vision.matching import match
from realitydiff.vision.perception import Detection, FrameCache, LearnedPerceptor, MarkerPerceptor, get_perceptor


def canvas():
    image = Image.new("RGB", (160, 120), (90, 90, 90))
    draw = ImageDraw.Draw(image)
    draw.rectangle((5, 5, 29, 25), fill=(200, 50, 30))
    draw.ellipse((42, 8, 66, 32), fill=(15, 210, 60))
    draw.polygon([(80, 30), (94, 6), (108, 30)], fill=(28, 62, 240))
    return np.array(image)


def marker(x, colour=(1, 0, 0), label="rectangle", quality=1.0):
    mask = np.zeros((100, 120), dtype=bool)
    mask[10:20, x:x + 10] = True
    vector = np.array(colour, np.float32)
    return Detection(label, (x, 10, x + 10, 20), .92, mask, vector, vector, quality)


class PerceptionTests(TestCase):
    def test_demo_classes_masks_and_exclusive_endpoints(self):
        objects = MarkerPerceptor(.35, 64).infer(canvas())
        self.assertEqual({obj.label for obj in objects}, {"circle", "rectangle", "triangle"})
        for obj in objects:
            ys, xs = np.where(obj.mask)
            self.assertEqual(obj.box, (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
            self.assertAlmostEqual(float(np.linalg.norm(obj.embedding)), 1., places=5)

    def test_neutral_exposure_offsets_preserve_foreground_identity(self):
        detector = MarkerPerceptor(.35, 64)
        rgb = canvas()
        dark = np.clip(.68 * rgb + 17., 0, 255).astype(np.uint8)
        changes = match(detector.infer(rgb), detector.infer(dark), rgb.shape[:2])
        self.assertEqual([c["kind"] for c in changes], ["unchanged"] * 3)

    def test_touching_different_hues_keep_separate_masks(self):
        image = Image.new("RGB", (100, 72), (88, 88, 88))
        draw = ImageDraw.Draw(image)
        draw.rectangle((8, 16, 33, 44), fill=(162, 108, 22))
        draw.ellipse((34, 14, 63, 43), fill=(169, 23, 127))
        objects = MarkerPerceptor(.35, 64).infer(np.array(image))
        self.assertEqual({obj.label for obj in objects}, {"circle", "rectangle"})
        self.assertFalse((objects[0].mask & objects[1].mask).any())

    def test_hue_shift_under_exposure(self):
        first = np.full((70, 90, 3), 88, dtype=np.uint8)
        first[12:40, 15:50] = [52, 160, 129]
        after = first.copy()
        after[12:40, 15:50] = [65, 128, 202]
        after = np.uint8(after * .73 + 19)
        detector = MarkerPerceptor(.35, 64)
        events = match(detector.infer(first), detector.infer(after), first.shape[:2])
        self.assertEqual([x["kind"] for x in events], ["modified"])

    def test_global_correspondence_uses_appearance_after_reorder(self):
        before = [marker(8), marker(72, (0, 1, 0))]
        after = [marker(60, (0, 1, 0)), marker(35)]
        pairs = match(before, after, (100, 120))
        self.assertEqual([(x["before"], x["after"], x["kind"]) for x in pairs],
                         [(0, 1, "relocated"), (1, 0, "relocated")])

    def test_ambiguous_duplicate_is_not_an_addition(self):
        events = match([marker(50)], [marker(45), marker(55)], (100, 120))
        self.assertEqual([c["kind"] for c in events], ["ambiguous", "ambiguous"])

    def test_stationary_colour_change_uses_class_and_position(self):
        events = match([marker(7)], [marker(7, (0, 0, 1))], (100, 120))
        self.assertEqual(events[0]["kind"], "modified")

    def test_displaced_same_class_with_conflicting_appearance_needs_review(self):
        events = match([marker(7)], [marker(13, (0, 0, 1))], (120, 160))
        self.assertEqual([event["kind"] for event in events], ["ambiguous"])
        self.assertEqual((events[0]["before"], events[0]["after"]), (0, 0))

    def test_class_gate_and_empty_sides(self):
        self.assertEqual(match([], [], (1, 1)), [])
        events = match([marker(0)], [marker(0, label="circle")], (100, 120))
        self.assertEqual([c["kind"] for c in events], ["removed", "added"])

    def test_weak_mask_is_reviewable(self):
        events = match([], [marker(0, quality=0.)], (100, 120))
        self.assertEqual(events[0]["kind"], "ambiguous")

    def test_learned_profile_reports_missing_weights(self):
        with mock.patch.dict(os.environ, {"RD_YOLO_WEIGHTS": ""}):
            with self.assertRaisesRegex(RuntimeError, "RD_YOLO_WEIGHTS"):
                LearnedPerceptor(.35, 64)

    def test_frame_cache_bounds_and_caller_ownership(self):
        frame = np.zeros((100, 120, 3), dtype=np.uint8)
        cache = FrameCache(3500)
        first = cache.key(frame)
        original = marker(4)
        cache.put(first, [original])
        original.mask[:] = False
        returned = cache.get(first)[0]
        self.assertEqual(int(returned.mask.sum()), 100)
        returned.embedding[:] = 0
        self.assertEqual(float(cache.get(first)[0].embedding[0]), 1.)
        second = cache.key(frame + 1)
        cache.put(second, [marker(8)])
        self.assertIsNone(cache.get(first))
        self.assertLessEqual(cache.size, cache.budget_bytes)
        self.assertIsNotNone(cache.get(second))
        self.assertIsNone(FrameCache(0).key(frame))

    @skipUnless(os.getenv("RD_RUN_LEARNED_SMOKE") == "1", "Local learned checkpoints are opt-in.")
    def test_real_yolo_sam_clip(self):
        import ultralytics

        # The upstream package includes this photograph with a bus and people.
        source = Path(ultralytics.__file__).parent / "assets" / "bus.jpg"
        with Image.open(source) as image:
            rgb = image.convert("RGB")
            rgb.thumbnail((640, 640))
            frame = np.asarray(rgb)
        model = get_perceptor("learned")
        objects = model.infer(frame)
        self.assertIn("bus", [obj.label for obj in objects])
        text = model.encode_text("bus")
        for obj in objects:
            self.assertEqual(obj.mask.shape, frame.shape[:2])
            self.assertGreater(obj.mask.sum(), 0)
            self.assertEqual(obj.embedding.shape, text.shape)
            self.assertAlmostEqual(float(np.linalg.norm(obj.embedding)), 1., places=4)
        cached = model.infer(frame)
        self.assertEqual(len(cached), len(objects))
        np.testing.assert_array_equal(cached[0].mask, objects[0].mask)


if __name__ == "__main__":
    import unittest
    unittest.main()
