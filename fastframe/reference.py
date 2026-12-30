"""Registered reference comparison for explicitly known-good static UI."""
from dataclasses import dataclass
from math import isfinite
import numpy as np


@dataclass(frozen=True)
class ReferenceComparison:
    mae: float
    peak: float
    changed16: float
    max_tile_mae: float

    def __post_init__(self):
        if not all(isfinite(v) and v>=0 for v in (self.mae,self.peak,self.changed16,self.max_tile_mae)) or self.changed16>1:
            raise ValueError("invalid comparison metrics")

    def within(self, max_mae=0., max_peak=0., max_changed16=0., max_tile_mae=0.):
        limits=(max_mae,max_peak,max_changed16,max_tile_mae)
        if not all(isfinite(v) and v>=0 for v in limits) or max_changed16>1:
            raise ValueError("invalid tolerances")
        return all(v<=t for v,t in zip((self.mae,self.peak,self.changed16,self.max_tile_mae),limits))


def validate_pair(a,b):
    if not isinstance(a,np.ndarray) or not isinstance(b,np.ndarray) or a.dtype!=np.uint8 or b.dtype!=np.uint8:
        raise ValueError("expected uint8 arrays")
    if a.shape!=b.shape or a.ndim not in (2,3) or (a.ndim==3 and a.shape[2] not in (3,4)) or min(a.shape[:2])<8:
        raise ValueError("reference must be registered and identical in shape")


def compare_reference(candidate,reference):
    validate_pair(candidate,reference)
    a,b=candidate,reference
    if a.ndim==3:a,b=a[:,:,:3],b[:,:,:3]
    d=np.abs(a.astype(np.int16)-b.astype(np.int16))
    peak_per_pixel=d.max(axis=2) if d.ndim==3 else d
    h,w=d.shape[:2]
    tile=max(float(d[y:y+32,x:x+32].mean()) for y in range(0,h,32) for x in range(0,w,32))
    return ReferenceComparison(float(d.mean()),float(d.max()),float(np.mean(peak_per_pixel>=16)),tile)


def route_known_reference(findings, required, comparison, *, tolerances=None, ambiguous=()):
    """Only a registered, known-clean reference can explain spatial findings.

    Default tolerances demand an exact pixel match. Call this function only
    for sources whose displayed content is expected to match the reference.
    Raw findings stay unchanged; temporal observations cannot be explained by
    a static reference. A mismatch requests review even if no artifact trips.
    """
    from .routing import route_findings
    tolerances={} if tolerances is None else dict(tolerances)
    matched=comparison.within(**tolerances)
    adjusted=[dict(f) for f in findings]
    explained=[]
    if matched:
        for f in adjusted:
            if f["name"] in ("blockiness","stripes") and f["status"]=="fail":
                f["status"]="pass"
                explained.append(f["name"])
    result=route_findings(adjusted,required,ambiguous=ambiguous)
    if not matched:
        result["review"].append("reference_mismatch")
        if result["action"]=="accept":result["action"]="review"
    result.update(reference_match=matched,reference_explained=explained)
    return result
