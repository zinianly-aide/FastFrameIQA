"""Deterministic synthetic benchmark. Each parent scene has a split-specific seed."""
import cv2
import numpy as np

from .features import ArtifactFeatures


def _scene(rng, w=384, h=256):
    low = rng.uniform(45, 210, (8, 12)).astype(np.float32)
    base = cv2.resize(low, (w, h), interpolation=cv2.INTER_CUBIC)
    detail = cv2.resize(rng.normal(0, 14, (h // 3, w // 3)).astype(np.float32),
                        (w, h), interpolation=cv2.INTER_LINEAR)
    gray = np.clip(base + detail, 30, 225).astype(np.uint8)
    for _ in range(9):
        center = tuple(rng.integers([0, 0], [w, h]).tolist())
        color = int(rng.integers(40, 215))
        cv2.circle(gray, center, int(rng.integers(5, 45)), color, -1)
    return gray


def _clip(x):
    return np.clip(x, 0, 255).astype(np.uint8)


def _blocks(gray, period, blend, offset):
    h, w = gray.shape
    low = cv2.resize(gray, (w // period, h // period), interpolation=cv2.INTER_AREA)
    blocks = cv2.resize(low, (w, h), interpolation=cv2.INTER_NEAREST)
    blocks = np.roll(blocks, offset, axis=(0, 1))
    # Partial replacement (alpha=1 models a fully block-quantized image).
    return cv2.addWeighted(gray, 1 - blend, blocks, blend, 0)


def _stripes(gray, period, strength, axis, phase):
    coord = np.arange(gray.shape[axis])
    wave = np.sin(coord * (2 * np.pi / period) + phase) * strength
    return _clip(gray.astype(np.float32) + (wave[:, None] if axis == 0 else wave[None, :]))


def records(split, groups):
    if split not in ("train", "dev", "test") or not 1 <= groups <= 10000:
        raise ValueError("invalid split or groups")
    start = {"train": 10000, "dev": 20000, "test": 30000}[split]
    for index in range(groups):
        seed = start + index
        rng = np.random.default_rng(seed)
        parent = f"synthetic-{seed}"
        a = _scene(rng)
        detector = ArtifactFeatures()
        period = int(rng.choice([8, 16]))
        block = _blocks(a, period, rng.uniform(.72, 1.0), (int(rng.integers(0, period)), int(rng.integers(0, period))))
        stripe = _stripes(a, int(rng.integers(9, 36)), rng.uniform(24, 48),
                          int(rng.integers(0, 2)), rng.uniform(0, 6))
        compressed = cv2.imdecode(cv2.imencode(".jpg", a, [cv2.IMWRITE_JPEG_QUALITY, 82])[1], 0)
        variants = [
            ("clean", a, False, False),
            ("blur", cv2.GaussianBlur(a, (0, 0), 2.0), False, False),
            ("noise", _clip(a + rng.normal(0, 12, a.shape)), False, False),
            ("jpeg82", compressed, False, False),
            ("flat", np.full_like(a, int(rng.integers(30, 220))), False, False),
            ("blocks", block, True, False),
            ("stripes", stripe, False, True),
            ("blocks-stripes", _stripes(block, int(rng.integers(9, 36)), 38, 0, 1.), True, True),
        ]
        for name, image, b, s in variants:
            yield dict(id=f"{parent}/{name}", group=parent, split=split,
                       labels={"blockiness": b, "stripes": s},
                       features=detector.extract(image))
        for name, label in [("stable", False), ("ramp", False), ("fast-ramp", False), ("jitter", False), ("single-flash", False), ("moving", False),
                            ("flicker", True), ("cut", False)]:
            detector = ArtifactFeatures(temporal=True)
            amp = int(rng.integers(10, 30))
            for k in range(12):
                if name == "flicker":
                    frame = _clip(a.astype(np.int16) + amp * (-1)**k)
                elif name == "ramp":
                    frame = _clip(a.astype(np.int16) + k * 2)
                elif name == "fast-ramp":
                    frame = _clip(a.astype(np.int16) - 45 + k * 9)
                elif name == "jitter":
                    frame = _clip(a.astype(np.int16) + 2 * (-1)**k)
                elif name == "single-flash":
                    frame = _clip(a.astype(np.int16) + (45 if k == 8 else 0))
                elif name == "moving":
                    frame = np.roll(a, k * 2, axis=1)
                elif name == "cut":
                    frame = a if k < 8 else np.fliplr(a).copy()
                else:
                    frame = a
                features = detector.extract(frame)
            yield dict(id=f"{parent}/{name}", group=parent, split=split,
                       labels={"flicker": label}, features=features)
