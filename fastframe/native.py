"""Explicitly opt in to a locally built scanline kernel."""
import ctypes
from pathlib import Path
import numpy as np


class NativeProfiles:
    def __init__(self, path):
        self.library = ctypes.CDLL(str(Path(path).resolve()))
        self.function = self.library.ff_profiles
        self.function.argtypes = [
            np.ctypeslib.ndpointer(dtype=np.uint8, ndim=2, flags="C_CONTIGUOUS"),
            ctypes.c_int, ctypes.c_int,
            np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags=("C_CONTIGUOUS", "WRITEABLE")),
            np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags=("C_CONTIGUOUS", "WRITEABLE")),
        ]
        self.function.restype = ctypes.c_int

    def __call__(self, samples):
        if samples.ndim != 2 or samples.dtype != np.uint8:
            raise ValueError("native profile expects uint8 2D sample")
        a = np.ascontiguousarray(samples)
        rows, cols = a.shape
        if not 0 < rows <= 65536 or not 2 <= cols < 2**31:
            raise ValueError("unsupported profile shape")
        ab, si = np.empty(cols - 1, np.int32), np.empty(cols - 1, np.int32)
        if self.function(a, rows, cols, ab, si) != 0:
            raise RuntimeError("native profile failed")
        return ab.astype(np.float64) / rows, si.astype(np.float64) / rows
