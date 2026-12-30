"""Full C++ detector wrapper, no OpenCV calls in native execution."""
import ctypes as C
import math
from pathlib import Path

import numpy as np

FIELDS = """score reasons repeated suspected_freeze mean contrast near_black near_white levels
channel_span channel_std_max lap_var native_lap_rms detail noise_sigma frame_mad
sharpness brightness contrast_part cleanliness tones block_ratio block_excess block_period
block_evidence stripe_amplitude stripe_coherence stripe_periodicity stripe_period stripe_axis
stripe_evidence flicker_amplitude flicker_alternation flicker_evidence block_status stripe_status flicker_status""".split()
REASONS = ["黑屏或接近全黑", "白屏或接近全白", "纯色或几乎无变化", "疑似模糊或缺乏细节",
           "亮度偏低", "亮度偏高", "对比度不足", "高频噪点偏多", "灰度层次较少", "疑似冻结或静止画面"]
STATUS = ["pass", "fail", "unknown"]


class NativeDetector:
    """One context per ordered stream. Explicitly load a trusted locally built library."""

    def __init__(self, library, *, order="BGR", max_side=320, temporal=False, freeze_after=None, mad_threshold=1.5):
        if order not in ("BGR", "RGB"):
            raise ValueError("order must be BGR or RGB")
        self.order = order
        self.lib = C.CDLL(str(Path(library).resolve()))
        self.lib.ff_result_size.restype = C.c_int
        if self.lib.ff_result_size() != len(FIELDS):
            raise ValueError("incompatible detector ABI")
        self.lib.ff_create.argtypes = [C.c_int, C.c_int, C.c_int, C.c_double]
        self.lib.ff_create.restype = C.c_void_p
        self.lib.ff_destroy.argtypes = [C.c_void_p]
        self.lib.ff_destroy.restype = None
        self.lib.ff_reset.argtypes = [C.c_void_p]
        self.lib.ff_reset.restype = None
        self.lib.ff_set_thresholds.argtypes = [C.c_void_p] + [C.c_double] * 4
        self.lib.ff_set_thresholds.restype = C.c_int
        self.lib.ff_set_rule.argtypes = [C.c_void_p,C.c_int,C.POINTER(C.c_int),C.POINTER(C.c_double),C.c_int,C.c_double,C.c_int]
        self.lib.ff_set_rule.restype = C.c_int
        self.lib.ff_analyze.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t, C.c_int, C.c_int,
                                        C.c_size_t, C.c_int, C.POINTER(C.c_double), C.c_size_t]
        self.lib.ff_analyze.restype = C.c_int
        self.lib.ff_compare_frames.argtypes = [C.c_void_p,C.c_size_t,C.c_size_t,
            C.c_void_p,C.c_size_t,C.c_size_t,C.c_int,C.c_int,C.c_int,C.POINTER(C.c_double),C.c_size_t]
        self.lib.ff_compare_frames.restype = C.c_int
        self.handle = self.lib.ff_create(max_side, int(temporal), freeze_after or 0, mad_threshold)
        if not self.handle:
            raise ValueError("invalid detector options")
        self.out = (C.c_double * len(FIELDS))()

    def close(self):
        if getattr(self, "handle", None):
            self.lib.ff_destroy(self.handle)
            self.handle = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def __del__(self):
        self.close()

    def _ensure_open(self):
        if not self.handle:
            raise RuntimeError("detector closed")

    def reset(self):
        self._ensure_open()
        self.lib.ff_reset(self.handle)

    def set_thresholds(self, block, stripe, flicker, margin=.1):
        self._ensure_open()
        if self.lib.ff_set_thresholds(self.handle, block, stripe, flicker, margin):
            raise ValueError("invalid thresholds")

    def load_rules(self,path):
        from .rules import load_rules
        self._ensure_open()
        names=("blockiness","stripes","flicker")
        rules=load_rules(path)
        if {r.name for r in rules}!=set(names):
            raise ValueError("native backend requires the three supported artifact names")
        # Validate every rule before mutating any state.
        data=[]
        for rule in rules:
            if not 1<=len(rule.terms)<=2:
                raise ValueError("native backend supports 1 or 2 terms")
            ids=[FIELDS.index(t.feature) for t in rule.terms]
            if any(not 21<=i<=33 or i==29 for i in ids):
                raise ValueError("unsupported native artifact feature")
            thresholds=[t.threshold for t in rule.terms]
            data.append((names.index(rule.name),ids,thresholds,rule.margin,int(rule.enabled)))
        for name,ids,thresholds,margin,enabled in data:
            n=len(ids)
            if self.lib.ff_set_rule(self.handle,name,(C.c_int*n)(*ids),(C.c_double*n)(*thresholds),n,margin,enabled):
                raise ValueError("invalid native rule")

    def compare_reference(self, candidate, reference):
        self._ensure_open()
        from .reference import validate_pair, ReferenceComparison
        validate_pair(candidate, reference)
        a,b = np.ascontiguousarray(candidate),np.ascontiguousarray(reference)
        h,w=a.shape[:2]
        fmt=1 if a.ndim==2 else a.shape[2]+(2 if self.order=="RGB" else 0)
        out=(C.c_double*4)()
        if self.lib.ff_compare_frames(a.ctypes.data,a.nbytes,a.strides[0],
            b.ctypes.data,b.nbytes,b.strides[0],w,h,fmt,out,len(out)):
            raise ValueError("native reference compare rejected frame")
        return ReferenceComparison(*out)

    def check(self, frame):
        self._ensure_open()
        if not isinstance(frame, np.ndarray) or frame.dtype != np.uint8:
            raise ValueError("expected uint8 ndarray")
        if frame.ndim != 2 and (frame.ndim != 3 or frame.shape[2] not in (3, 4)):
            raise ValueError("expected grayscale or 3/4 channel frame")
        a = np.ascontiguousarray(frame)
        h, w = a.shape[:2]
        fmt = 1 if a.ndim == 2 else a.shape[2] + (2 if self.order == "RGB" else 0)
        rc = self.lib.ff_analyze(self.handle, a.ctypes.data, a.nbytes, w, h, a.strides[0], fmt, self.out, len(FIELDS))
        if rc:
            raise ValueError(f"native analyze returned {rc}")
        raw = dict(zip(FIELDS, self.out))
        raw = {k: v if math.isfinite(v) else None for k, v in raw.items()}
        score = raw["score"]
        grade = next((g for t, g in [(85,"优"),(70,"良"),(50,"一般"),(30,"差")] if score >= t), "不可用")
        flags = int(raw["reasons"])
        quality = dict(score=score, grade=grade, reasons=[name for i,name in enumerate(REASONS) if flags & (1<<i)],
                       metrics={k: raw[k] for k in FIELDS[4:16]},
                       parts=dict(sharpness=raw["sharpness"], brightness=raw["brightness"],
                                  contrast=raw["contrast_part"], cleanliness=raw["cleanliness"], tones=raw["tones"]),
                       repeated=int(raw["repeated"]), suspected_freeze=bool(raw["suspected_freeze"]))
        features = {k:raw[k] for k in FIELDS[21:34]}
        features["stripe_axis"] = ["vertical","horizontal"][int(raw["stripe_axis"])] if raw["stripe_axis"] is not None else None
        findings = dict(zip(("blockiness","stripes","flicker"), (STATUS[int(raw[k])] for k in FIELDS[34:])))
        # Keep raw metrics (and thresholds in the caller's profile) inspectable.
        return {"quality":quality, "features":features, "statuses":findings}
