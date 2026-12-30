import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np

from demo import scene, variants
from simple_iqa import FrameQuality


class QualityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.clean = scene()
        cls.samples = {k: FrameQuality().check(v) for k, v in variants(cls.clean)}

    def test_reference(self):
        self.assertGreaterEqual(self.samples["clean"].score, 85)
        self.assertEqual(self.samples["clean"].reasons, [])

    def test_black_white_color(self):
        for k, expected in [("black", 0), ("white", 0), ("flat", 5)]:
            self.assertEqual(self.samples[k].score, expected)
        self.assertEqual(FrameQuality().check(np.full((32, 32), 128, np.uint8)).score, 5)

    def test_noise_not_rewarded_as_detail(self):
        self.assertLess(self.samples["noise"].score, 50)
        self.assertIn("高频噪点偏多", self.samples["noise"].reasons)
        rng = np.random.default_rng(9)
        for w, h in [(320, 180), (1280, 720), (1920, 1080)]:
            a = scene(w, h)
            scores = []
            for sigma in (0, 15, 20, 30):
                b = np.clip(a + rng.normal(0, sigma, a.shape), 0, 255).astype(np.uint8)
                scores.append(FrameQuality().check(b).score)
            self.assertEqual(scores, sorted(scores, reverse=True))
            self.assertLess(scores[1], 85)
            self.assertLess(scores[2], 50)

    def test_blur(self):
        self.assertLess(self.samples["blur"].score, 50)
        self.assertIn("模糊", str(self.samples["blur"].reasons))

    def test_exposure_and_contrast(self):
        self.assertIn("亮度偏低", self.samples["dark"].reasons)
        bright = (225 + self.clean * 0.1).astype(np.uint8)
        self.assertIn("亮度偏高", FrameQuality().check(bright).reasons)
        self.assertIn("对比度不足", self.samples["low_contrast"].reasons)

    def test_static_default(self):
        q = FrameQuality()
        for _ in range(5):
            self.assertEqual(q.check(self.clean), self.samples["clean"])

    def test_repeat_and_recovery(self):
        q = FrameQuality(freeze_after=3)
        frame = self.clean.copy()
        for i in range(4):
            r = q.check(frame)
            self.assertEqual(r.repeated, i)
            self.assertEqual(r.suspected_freeze, i == 3)
        self.assertEqual(r.score, 20)
        frame[40:54, 40:54] = 255
        self.assertEqual(q.check(frame).repeated, 0)
        self.assertEqual(q.check(frame).repeated, 1)
        q.reset()
        self.assertIsNone(q.check(frame).metrics["frame_mad"])
        self.assertIsNone(q.check(frame[:, :200]).metrics["frame_mad"])

    def test_slow_fade_does_not_freeze(self):
        q = FrameQuality(freeze_after=3)
        for level in range(100, 110):
            r = q.check(np.full((90, 160), level, np.uint8))
            self.assertFalse(r.suspected_freeze)

    def test_color_order_and_alpha(self):
        bgr = self.clean
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        bgra = cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA)
        bgra[:, :, 3] = 0
        self.assertEqual(FrameQuality(order="RGB").check(rgb), self.samples["clean"])
        self.assertEqual(FrameQuality().check(bgra), self.samples["clean"])

    def test_shapes_json_and_range(self):
        rng = np.random.default_rng(77)
        q = FrameQuality()
        for shape in [(8, 8), (9, 32), (33, 33), (64, 320), (97, 161),
                      (119, 205, 3), (2001, 8, 4), (720, 1280), (721, 405, 3)]:
            a = rng.integers(0, 256, shape, dtype=np.uint8)
            result = q.check(a)
            self.assertTrue(0 <= result.score <= 100)
            json.dumps(result.to_dict(), allow_nan=False)

    def test_invalid(self):
        for a in [None, np.empty((9, 9)), np.zeros((8, 8, 2), np.uint8),
                  np.zeros((7, 100), np.uint8), np.zeros((8,), np.uint8)]:
            with self.assertRaises(ValueError):
                FrameQuality().check(a)
        for kw in [dict(max_side=0), dict(order="XY"), dict(freeze_after=0),
                   dict(mad_threshold=-1)]:
            with self.assertRaises(ValueError):
                FrameQuality(**kw)

    def test_cli(self):
        script = str(Path(__file__).with_name("simple_iqa.py"))
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "sample.png")
            self.assertTrue(cv2.imwrite(path, self.clean))
            data = subprocess.check_output([sys.executable, script, path])
            self.assertEqual(json.loads(data)["score"], self.samples["clean"].score)
            path = str(Path(folder) / "sample.avi")
            writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 10, (320, 180))
            self.assertTrue(writer.isOpened())
            try:
                for _ in range(4):
                    writer.write(scene(320, 180))
                writer.write(np.zeros((180, 320, 3), np.uint8))
            finally:
                writer.release()
            data = subprocess.check_output([sys.executable, script, "--video", path,
                                            "--freeze-after", "2"])
            reports = [json.loads(line) for line in data.splitlines()]
            self.assertEqual([x["suspected_freeze"] for x in reports],
                             [False, False, True, True, False])
            self.assertEqual(reports[-1]["score"], 0)


if __name__ == "__main__":
    unittest.main()
