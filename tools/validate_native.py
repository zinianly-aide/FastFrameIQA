"""Cross-backend validation and export non-sensitive synthetic JNI vectors."""
import argparse
import json
from pathlib import Path
import struct
import sys

# Support execution from repository root via python -m tools.validate_native.
import cv2
import numpy as np

from demo import scene, variants
from fastframe import DetectorSuite
from fastframe.fixtures import _scene, _blocks, _stripes
from fastframe.native_detector import NativeDetector, REASONS, STATUS


def synthetic():
    for w, h in ((320, 180), (401, 303), (1280, 720), (1920, 1080), (1080, 1920), (33,35)):
        for name, image in variants(scene(w,h)):
            yield f"{w}x{h}/{name}", image, True
    a = _scene(np.random.default_rng(926))
    for period in (8,16):
        yield f"block/{period}", _blocks(a,period,.9,(3,5)), True
    for axis in (0,1):
        yield f"stripe/{axis}", _stripes(a,18,36,axis,.3), True
    yield "gray", a, True
    yield "alpha", cv2.cvtColor(a,cv2.COLOR_GRAY2BGRA), True
    for tag in ("repeat","flicker","ramp","jitter","motion","cut"):
        for i in range(12):
            if tag=="repeat": f=a
            elif tag=="flicker": f=np.clip(a.astype(np.int16)+18*(-1)**i,0,255).astype(np.uint8)
            elif tag=="ramp": f=np.clip(a.astype(np.int16)-45+i*9,0,255).astype(np.uint8)
            elif tag=="jitter": f=np.clip(a.astype(np.int16)+2*(-1)**i,0,255).astype(np.uint8)
            elif tag=="motion": f=np.roll(a,2*i,axis=1)
            else: f=a if i<8 else np.fliplr(a).copy()
            yield f"{tag}/{i}", f, i==0


def expected(result):
    quality=result["quality"]
    flags=sum(1<<REASONS.index(x) for x in quality["reasons"])
    by_name={x["name"]:x["status"] for x in result["findings"]}
    status=[STATUS.index(by_name[k]) for k in ("blockiness","stripes","flicker")]
    return quality["score"], flags, *status, quality["repeated"], int(quality["suspected_freeze"])


def write_vectors(path):
    # Use subset of all stills to keep transport small; all temporal fixtures
    # run on real device. Python reference values are generated before device test.
    cases=[c for c in synthetic() if c[1].nbytes<1_000_000 or c[0].endswith("/clean") and c[0].startswith("1920x1080")]
    p=DetectorSuite(temporal=True,freeze_after=3)
    with open(path,"wb") as f:
        f.write(struct.pack(">II",0x46465631,len(cases)))
        for i,(name,a,reset) in enumerate(cases):
            if reset:p.reset()
            expected_result=expected(p.check(a))
            h,w=a.shape[:2];c=1 if a.ndim==2 else a.shape[2]
            stride=w*c+(5 if reset and i%3==0 else 0)
            rows=np.zeros((h,stride),np.uint8)
            rows[:,:w*c]=a.reshape(h,w*c)
            f.write(struct.pack(">6id6i",int(reset),w,h,c,stride,rows.nbytes,*expected_result))
            f.write(rows.tobytes())
    print("wrote synthetic vectors: ",len(cases),Path(path).stat().st_size)


def validate(library, photos=None):
    p=DetectorSuite(temporal=True,freeze_after=3)
    cases=list(synthetic())
    if photos:
        for path in sorted(Path(photos).glob("*.png")):
            a=cv2.imread(str(path))
            if a is not None:cases.append(("photo/"+path.name,a,True))
    results={"cases":len(cases),"score_max_abs_diff":0.,"grade_mismatches":0,
             "status_mismatches":0,"reason_mismatches":0,"repeat_mismatches":0}
    differences=[]
    feature_errors={}
    with NativeDetector(library,temporal=True,freeze_after=3) as n:
        for name,a,reset in cases:
            if reset:p.reset();n.reset()
            x=p.check(a);y=n.check(a)
            q=x["quality"];r=y["quality"]
            delta=abs(q["score"]-r["score"])
            results["score_max_abs_diff"]=max(results["score_max_abs_diff"],delta)
            st={f["name"]:f["status"] for f in x["findings"]}
            flags=[q["grade"]!=r["grade"],st!=y["statuses"],q["reasons"]!=r["reasons"],
                   (q["repeated"],q["suspected_freeze"])!=(r["repeated"],r["suspected_freeze"])]
            for k,v in zip(("grade_mismatches","status_mismatches","reason_mismatches","repeat_mismatches"),flags):
                results[k]+=int(v)
            if any(flags) or delta>1:
                differences.append(dict(name=name,score=[q["score"],r["score"]],python=st,native=y["statuses"],flags=flags))
            for k,v in x["features"].items():
                u=y["features"].get(k)
                if isinstance(v,(float,int)) and isinstance(u,(float,int)):
                    feature_errors[k]=max(feature_errors.get(k,0.),abs(v-u))
    results["artifact_metric_max_abs_diff"]=feature_errors
    results["differences"]=differences
    print(json.dumps(results,ensure_ascii=False,indent=2))
    if differences:
        raise SystemExit("native result mismatch")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library")
    parser.add_argument("--photos",help="optional local system/test photos (not exported)")
    parser.add_argument("--vectors",help="export synthetic-only device vectors")
    args=parser.parse_args()
    if not (args.library or args.vectors):parser.error("choose --library and/or --vectors")
    if args.library:validate(args.library,args.photos)
    if args.vectors:write_vectors(args.vectors)


if __name__=="__main__":main()
