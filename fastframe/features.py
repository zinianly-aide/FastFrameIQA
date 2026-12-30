"""Compact, CPU-only spatial and temporal artifact features."""
from collections import deque
import math
import cv2
import numpy as np


def _axis_samples(length, count=64):
    return ((np.arange(min(length, count)) + 0.5) * length / min(length, count)).astype(np.intp)


def _gray(a, order):
    if a.ndim == 2:
        return a
    return cv2.cvtColor(a, cv2.COLOR_BGR2GRAY if order == "BGR" else cv2.COLOR_RGB2GRAY)


def _profiles(samples):
    # Each row crosses all native coordinates; never resize before phase analysis.
    d = np.diff(samples.astype(np.int16), axis=1)
    absolute = np.abs(d).mean(axis=0)
    signed = d.mean(axis=0)
    return absolute, signed


def _block(absolute, period):
    # d[i] crosses the boundary between native pixels i and i+1.
    if absolute.size < period * 4:
        return None
    levels = np.array([absolute[k::period].mean() for k in range(period)])
    mean_other = float(np.median(levels))
    excess = max(0.0, float(levels.max()) - mean_other)
    return excess / (mean_other + 1), excess


def _stripe(absolute, signed):
    n = signed.size
    if n < 64:
        return None
    # A horizontal/vertical band contributes gradients with the same sign
    # along the sampled scanlines. Windowing reduces boundary leakage.
    coherent = np.abs(signed)
    amplitude = float(np.percentile(coherent, 90))
    coherence = float(np.sum(coherent) / (np.sum(absolute) + 1e-9))
    centered = signed - signed.mean()
    spectrum = np.abs(np.fft.rfft(centered * np.hanning(n))) ** 2
    lo, hi = max(2, math.ceil(n / 64)), min(spectrum.size - 1, n // 4)
    if lo > hi:
        return None
    peak = int(np.argmax(spectrum[lo:hi + 1])) + lo
    energy = float(spectrum[peak - 1:peak + 2].sum() / (spectrum[1:].sum() + 1e-9))
    return amplitude, coherence, min(1., energy), n / peak


class ArtifactFeatures:
    """State belongs to one ordered stream. Input is uint8 gray/BGR/RGB(A)."""

    def __init__(self, order="BGR", temporal=False, window=8, profiles=None):
        if order not in ("BGR", "RGB") or not isinstance(window, int) or window < 4:
            raise ValueError("invalid order or window (<4)")
        self.order, self.temporal, self.window = order, temporal, window
        self._profiles = profiles if profiles is not None else _profiles
        self.reset()

    def reset(self):
        self._shape = None
        self._prev = None
        self._history = deque(maxlen=self.window)
        self._ys = self._xs = None

    def extract(self, frame):
        if not isinstance(frame, np.ndarray) or frame.dtype != np.uint8:
            raise ValueError("expected uint8 ndarray")
        if frame.ndim not in (2, 3) or (frame.ndim == 3 and frame.shape[2] not in (3, 4)):
            raise ValueError("expected gray or 3/4-channel image")
        h, w = frame.shape[:2]
        if min(h, w) < 8:
            raise ValueError("image too small")
        if frame.shape != self._shape:
            self.reset()
            self._shape = frame.shape
            self._ys, self._xs = _axis_samples(h), _axis_samples(w)

        # Gather <=64 scanlines in each direction. Native coordinates retain
        # codec phase; color conversion visits only sampled pixels.
        rows = _gray(np.ascontiguousarray(frame[self._ys, :]), self.order)
        cols = _gray(np.ascontiguousarray(frame[:, self._xs]), self.order)
        xabs, xsign = self._profiles(rows)
        yabs, ysign = self._profiles(cols.T)
        blocks = []
        for period in (8, 16):
            x, y = _block(xabs, period), _block(yabs, period)
            if x is not None and y is not None:
                blocks.append((min(x[0], y[0]), min(x[1], y[1]), period))
        # A block grid needs evidence in both axes at the same period.
        block = max(blocks, key=lambda v: v[0] * v[1]) if blocks else (None,) * 3

        stripes = [(s, axis) for s, axis in [(_stripe(xabs, xsign), "vertical"),
                   (_stripe(yabs, ysign), "horizontal")] if s is not None]
        if stripes:
            values, axis = max(stripes, key=lambda item: np.prod(item[0][:3]))
        else:
            values, axis = (None,) * 4, None
        metrics = dict(zip(("stripe_amplitude", "stripe_coherence", "stripe_periodicity",
                            "stripe_period"), values))
        metrics["stripe_axis"] = axis
        a, c, p, _ = values
        metrics["stripe_evidence"] = a * c * p if a is not None else None
        ratio, excess, period = block
        metrics.update(block_ratio=ratio, block_excess=excess, block_period=period,
                       block_evidence=ratio * excess if ratio is not None else None,
                       flicker_amplitude=None, flicker_alternation=None,
                       flicker_evidence=None)
        if self.temporal:
            # Small aligned sample of each frame, then robust common-mode shift.
            sample = _gray(np.ascontiguousarray(frame[np.ix_(self._ys, self._xs)]),
                           self.order).astype(np.int16)
            if self._prev is not None:
                d = sample - self._prev
                shift = float(np.median(d))
                centered = np.abs(d - shift)
                # A scene cut or local motion isn't reliable flicker evidence.
                if float(np.median(centered)) > 3 or float(np.mean(centered <= 5)) < .75:
                    self._history.clear()
                else:
                    self._history.append(shift)
            self._prev = sample
            if len(self._history) == self.window:
                shifts = np.array(self._history)
                amp = float(np.median(np.abs(shifts)))
                alternation = float(np.mean(shifts[1:] * shifts[:-1] < 0))
                metrics.update(flicker_amplitude=amp, flicker_alternation=alternation,
                               flicker_evidence=amp * alternation)
        return metrics
