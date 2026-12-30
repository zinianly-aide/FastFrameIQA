"""CPU-only perceptual checks for uint8 frames. All processing stays local."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from math import exp, log, log1p
from typing import Optional

import cv2
import numpy as np


@dataclass(frozen=True)
class Result:
    score: float
    grade: str
    reasons: list[str]
    metrics: dict
    parts: dict[str, float]
    repeated: int = 0
    suspected_freeze: bool = False

    def to_dict(self):
        return asdict(self)


def _ramp(x, low, high):
    return min(1.0, max(0.0, (x - low) / (high - low)))


def _grade(score):
    for threshold, name in [(85, "优"), (70, "良"), (50, "一般"), (30, "差")]:
        if score >= threshold:
            return name
    return "不可用"


def _axis(length):
    # Sample native pixels, keeping adjacent pairs intact for the Haar filter.
    width = min(32, length // 2 * 2)
    count = min(5, length // width)
    starts = ((np.arange(count) + 0.5) * length / count - width / 2).astype(np.int32)
    return (starts[:, None] + np.arange(width)).ravel().astype(np.float32)


def _gray(frame, order):
    if frame.ndim == 2:
        return frame
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY if order == "BGR" else cv2.COLOR_RGB2GRAY)


def _sigma(gray, tiled=False):
    # Median absolute diagonal Haar coefficient. Horizontal/vertical edges
    # cancel; one strong contour does not dominate the estimate.
    a = gray.astype(np.int16)
    diff = a[::2, ::2] - a[::2, 1::2] - a[1::2, ::2] + a[1::2, 1::2]
    if tiled and min(diff.shape) >= 32:
        # A lower quartile of local estimates reduces false alarms on textures.
        tiles = np.abs(diff).reshape(diff.shape[0] // 16, 16, -1, 16)
        tiles = tiles.transpose(0, 2, 1, 3).reshape(-1, 256)
        medians = np.partition(tiles, 127, axis=1)[:, 127]
        return int(np.sort(medians)[len(medians) // 4]) / 1.349
    hist = np.bincount(np.abs(diff).ravel(), minlength=511)
    return int(hist.cumsum().searchsorted((diff.size + 1) // 2)) / 1.349


def _features(small, gray, native):
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
    mean, std = cv2.meanStdDev(gray)
    channel_mean, channel_std = cv2.meanStdDev(small)
    lap = cv2.Laplacian(gray, cv2.CV_16S)
    lap_std = float(cv2.meanStdDev(lap)[1][0, 0])
    noise = _sigma(native, tiled=True)
    native_lap = cv2.Laplacian(native, cv2.CV_16S)
    # Exclude artificial boundaries where patches are stitched together.
    if min(native.shape) >= 32:
        tiles = native_lap.reshape(native.shape[0] // 32, 32, -1, 32)
        native_lap = tiles[:, 1:-1, :, 1:-1].reshape(-1)
    native_rms = cv2.norm(native_lap) / native_lap.size**0.5
    thumb_noise = _sigma(gray[:gray.shape[0] // 2 * 2, :gray.shape[1] // 2 * 2])
    # Independent noise contributes (4^2 + 4) * variance to the Laplacian.
    # Limit correction because genuine fine texture also has a Haar response.
    detail = max(0.08 * lap_std**2, lap_std**2 - 20 * thumb_noise**2)
    return dict(
        mean=float(mean[0, 0]), contrast=float(std[0, 0]),
        near_black=float(hist[:9].sum()) / gray.size,
        near_white=float(hist[247:].sum()) / gray.size,
        levels=int(np.count_nonzero(hist >= max(1, gray.size * 0.0002))),
        channel_span=float(np.ptp(channel_mean)), channel_std_max=float(channel_std.max()),
        lap_var=lap_std**2, native_lap_rms=native_rms, detail=detail, noise_sigma=noise,
    )


_WEIGHTS = dict(sharpness=3, brightness=1.5, contrast=2, cleanliness=3, tones=1)


def _score(m):
    mean = m["mean"]
    sharpness = _ramp(log1p(m["detail"]), log1p(3), log1p(160))
    # Strong blur can look sharp after downsampling. Ignore empty patches
    # so a blank area of a slide is not evidence of defocus.
    if m["native_lap_rms"] > 0.45:
        sharpness = min(sharpness, _ramp(m["native_lap_rms"], 1.9, 7))
    parts = dict(
        sharpness=sharpness,
        brightness=_ramp(mean, 12, 62) * (1 - _ramp(mean, 208, 248)),
        contrast=_ramp(m["contrast"], 6, 40),
        cleanliness=1 - _ramp(m["noise_sigma"], 4, 12),
        tones=_ramp(m["levels"], 8, 100),
    )
    if m["channel_span"] < 12:
        if m["near_black"] >= 0.995:
            return 0.0, ["黑屏或接近全黑"], parts
        if m["near_white"] >= 0.995:
            return 0.0, ["白屏或接近全白"], parts
    if m["channel_std_max"] < 1.5 and m["noise_sigma"] < 3:
        return 5.0, ["纯色或几乎无变化"], parts
    reasons = []
    if parts["sharpness"] < 0.68:
        reasons.append("疑似模糊或缺乏细节")
    if parts["brightness"] < 0.75:
        reasons.append("亮度偏低" if mean < 128 else "亮度偏高")
    if parts["contrast"] < 0.75:
        reasons.append("对比度不足")
    if parts["cleanliness"] < 0.6:
        reasons.append("高频噪点偏多")
    if parts["tones"] < 0.55:
        reasons.append("灰度层次较少")
    weighted = sum(w * log((parts[k] + 0.03) / 1.03) for k, w in _WEIGHTS.items())
    return 100 * exp(weighted / sum(_WEIGHTS.values())), reasons, parts


class FrameQuality:
    """Use one instance per ordered stream. Call reset() after seeking or switching sources."""

    def __init__(self, max_side: int = 320, *, order: str = "BGR",
                 freeze_after: Optional[int] = None, mad_threshold: float = 1.5):
        if order not in ("BGR", "RGB"):
            raise ValueError("order must be BGR or RGB")
        if not isinstance(max_side, int) or max_side < 8:
            raise ValueError("max_side must be an integer >= 8")
        if freeze_after is not None and (not isinstance(freeze_after, int) or freeze_after < 1):
            raise ValueError("freeze_after must be a positive number of frame intervals")
        if not 0 <= mad_threshold <= 255:
            raise ValueError("mad_threshold must be in [0,255]")
        self.max_side, self.order = max_side, order
        self.freeze_after, self.mad_threshold = freeze_after, mad_threshold
        self.reset()

    def reset(self):
        self._shape = None
        self._anchor = None
        self._repeats = 0
        self._maps = None

    def check(self, frame: np.ndarray) -> Result:
        if not isinstance(frame, np.ndarray) or frame.dtype != np.uint8:
            raise ValueError("expected a uint8 NumPy array")
        if frame.ndim not in (2, 3) or (frame.ndim == 3 and frame.shape[2] not in (3, 4)):
            raise ValueError("expected HxW, HxWx3 or HxWx4")
        h, w = frame.shape[:2]
        if min(h, w) < 8:
            raise ValueError("both image dimensions must be >= 8")
        if frame.shape != self._shape:
            self.reset()
            self._shape = frame.shape
            self._maps = np.meshgrid(_axis(w), _axis(h))
        scale = min(1.0, self.max_side / max(h, w))
        size = (max(2, round(w * scale)), max(2, round(h * scale)))
        small = cv2.resize(frame, size, interpolation=cv2.INTER_AREA) if scale < 1 else frame
        if small.ndim == 3 and small.shape[2] == 4:
            small = cv2.cvtColor(small, cv2.COLOR_BGRA2BGR)
        gray = _gray(small, self.order)
        native = _gray(cv2.remap(frame, *self._maps, cv2.INTER_NEAREST), self.order)
        m = _features(small, gray, native)
        score, reasons, parts = _score(m)
        mad = None
        if self.freeze_after is not None:
            if self._anchor is not None:
                delta = cv2.absdiff(small, self._anchor)
                mad = max(cv2.mean(delta)[:1 if small.ndim == 2 else 3])
                # Suppress MJPEG jitter without ignoring a small moving cursor.
                same = mad <= self.mad_threshold
                if same and mad > 0:
                    peak = cv2.norm(delta, cv2.NORM_INF)
                    if peak > 12:
                        same = peak <= 48 and cv2.norm(cv2.blur(delta, (5, 5)), cv2.NORM_INF) <= 15
                self._repeats = self._repeats + 1 if same else 0
            # A fixed reference prevents a slow fade accumulating as repeats.
            if not self._repeats:
                self._anchor = small.copy()
        freeze = self.freeze_after is not None and self._repeats >= self.freeze_after
        if freeze:
            reasons.append("疑似冻结或静止画面")
            score = min(score, 20.0)
        m = {k: round(v, 6) for k, v in m.items()}
        m["frame_mad"] = None if mad is None else round(mad, 6)
        score = round(score, 1)
        return Result(score, _grade(score), reasons, m,
                      {k: round(v, 4) for k, v in parts.items()}, self._repeats, freeze)


def _main():
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Local frame quality checks (JSON Lines)")
    parser.add_argument("paths", nargs="*", help="independent image files")
    parser.add_argument("--video", help="local video file")
    parser.add_argument("--freeze-after", type=int, help="repeated intervals before warning (video only)")
    parser.add_argument("--max-side", type=int, default=320)
    args = parser.parse_args()
    if bool(args.paths) == bool(args.video):
        parser.error("supply images or one --video file")
    if args.freeze_after is not None and not args.video:
        parser.error("--freeze-after requires --video")
    try:
        detector = FrameQuality(args.max_side, freeze_after=args.freeze_after)
    except ValueError as exc:
        parser.error(str(exc))

    def emit(source, frame, index=None):
        try:
            report = detector.check(frame).to_dict()
        except ValueError as exc:
            parser.error(f"{source}: {exc}")
        print(json.dumps(dict(source=source, index=index, **report), ensure_ascii=False))

    if args.video:
        cap = cv2.VideoCapture(args.video)
        try:
            index = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                emit(args.video, frame, index)
                index += 1
            if index == 0:
                parser.error(f"no frames decoded: {args.video}")
        finally:
            cap.release()
    else:
        for path in args.paths:
            frame = cv2.imread(path, cv2.IMREAD_COLOR)
            if frame is None:
                parser.error(f"cannot decode: {path}")
            emit(path, frame)


if __name__ == "__main__":
    _main()
