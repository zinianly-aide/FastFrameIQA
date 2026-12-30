"""Reproducible fixtures and latency benchmark. No downloads or external assets."""
import argparse
import json
import platform
import time

import cv2
import numpy as np

from simple_iqa import FrameQuality


def scene(width=1280, height=720):
    x, y = np.linspace(0, 1, width), np.linspace(0, 1, height)[:, None]
    base = (35 + 165 * x + 20 * y).astype(np.uint8)
    image = cv2.merge([base, base, base])
    unit = max(1, width // 320)
    for i in range(16):
        center = (int((i + 1) * width / 17), int(height * (0.48 + 0.21 * np.sin(i))))
        cv2.circle(image, center, unit * 9, (230, 230, 230), -1)
        cv2.circle(image, center, unit * 8, (65, 30, 10), unit)
    cv2.putText(image, "Frame 001 / CPU", (width // 12, height * 7 // 8),
                cv2.FONT_HERSHEY_SIMPLEX, width / 380, (245, 245, 245), unit, cv2.LINE_AA)
    return image


def variants(image, seed=42):
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, 30, image.shape).astype(np.float32)
    yield "clean", image
    yield "blur", cv2.GaussianBlur(image, (0, 0), 5)
    yield "noise", np.clip(image + noise, 0, 255).astype(np.uint8)
    yield "dark", (image * 0.16).astype(np.uint8)
    yield "low_contrast", (116 + image * 0.09).astype(np.uint8)
    yield "black", np.zeros_like(image)
    yield "white", np.full_like(image, 255)
    yield "flat", np.full_like(image, (255, 30, 15))


def benchmark(n):
    print(platform.machine(), platform.python_version(), "OpenCV", cv2.__version__,
          "NumPy", np.__version__, "OpenCV threads", cv2.getNumThreads())
    for w, h in [(320, 180), (1280, 720), (1920, 1080), (3840, 2160)]:
        image = scene(w, h)
        frames = [image, cv2.flip(image, 1)]
        detector = FrameQuality(freeze_after=30)
        for _ in range(20):
            detector.check(image)
        times = []
        for i in range(n):
            image = frames[i % 2]
            start = time.perf_counter_ns()
            detector.check(image)
            times.append((time.perf_counter_ns() - start) / 1e6)
        p50, p95 = np.percentile(times, [50, 95])
        print(f"{w}x{h} n={n} check() ms p50={p50:.3f} p95={p95:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench", type=int, metavar="N")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if args.bench is not None:
        if args.bench <= 0:
            parser.error("N must be positive")
        benchmark(args.bench)
    else:
        for name, frame in variants(scene()):
            result = FrameQuality().check(frame)
            if args.json:
                print(json.dumps({"sample": name, **result.to_dict()}, ensure_ascii=False))
            else:
                print(f"{name:14} {result.score:5.1f} {result.grade}  {' / '.join(result.reasons)}")
