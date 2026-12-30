"""Inspect local images or sequentially decoded video frames as JSON Lines."""
import argparse
import json
import time
import cv2
import numpy as np

from . import DEFAULT_RULES, DetectorSuite


def benchmark(rules, count, native_library=None):
    from demo import scene
    for w, h in [(320, 180), (1280, 720), (1920, 1080), (3840, 2160)]:
        frames = [scene(w, h), cv2.flip(scene(w, h), 1)]
        detector = DetectorSuite(rules, temporal=True, native_library=native_library)
        for i in range(20):
            detector.check(frames[i % 2])
        times = []
        for i in range(count):
            t = time.perf_counter_ns()
            detector.check(frames[i % 2])
            times.append((time.perf_counter_ns() - t) / 1e6)
        p50, p95 = np.percentile(times, [50, 95])
        print(f"{w}x{h} n={count} P50={p50:.3f}ms P95={p95:.3f}ms")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("images", nargs="*")
    p.add_argument("--video")
    p.add_argument("--rules", default=DEFAULT_RULES)
    p.add_argument("--native-library", help="optional locally built C++ scanline library")
    p.add_argument("--freeze-after", type=int)
    p.add_argument("--artifacts-only", action="store_true")
    p.add_argument("--bench", type=int)
    args = p.parse_args()
    if sum(bool(x) for x in (args.images, args.video, args.bench is not None)) != 1:
        p.error("provide images, --video, or --bench N")
    if args.bench is not None:
        if args.bench <= 0:
            p.error("benchmark count must be positive")
        benchmark(args.rules, args.bench, args.native_library)
        return
    if args.freeze_after and not args.video:
        p.error("--freeze-after requires video")
    suite = DetectorSuite(args.rules, temporal=bool(args.video), include_quality=not args.artifacts_only,
                          freeze_after=args.freeze_after, native_library=args.native_library)
    def emit(frame, source, index=None):
        print(json.dumps({"source": source, "index": index, **suite.check(frame)},
                         ensure_ascii=False, allow_nan=False))
    if args.video:
        cap = cv2.VideoCapture(args.video)
        i = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                emit(frame, args.video, i)
                i += 1
        finally:
            cap.release()
        if i == 0:
            p.error("no decoded frames")
    else:
        for path in args.images:
            frame = cv2.imread(path)
            if frame is None:
                p.error(f"cannot decode {path}")
            suite.reset()
            emit(frame, path)


if __name__ == "__main__":
    main()
