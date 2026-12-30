"""Codec stress probe: actual JPEG/H.264 encoding, known source references.
Encoder settings are interventions, not human-labeled business defects.
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import subprocess

import cv2
import numpy as np
from fastframe import DetectorSuite
from fastframe.reference import compare_reference, route_known_reference


def images(photos=None):
    h,w=256,384
    y,x=np.indices((h,w))
    checker=(((x//8+y//8)%2)*150+45).astype(np.uint8)
    stripes=np.rint(128+35*np.sin(x*2*np.pi/18)).astype(np.uint8)
    screen=np.full((h,w),205,np.uint8)
    cv2.rectangle(screen,(0,0),(w,45),40,-1)
    cv2.putText(screen,"STATUS   12:30",(12,30),cv2.FONT_HERSHEY_SIMPLEX,.6,245,1,cv2.LINE_AA)
    for i in range(4):
        cv2.rectangle(screen,(20,70+i*42),(364,101+i*42),220-i*13,-1)
        cv2.putText(screen,f"Line {i+1}  OK",(26,92+i*42),cv2.FONT_HERSHEY_SIMPLEX,.48,50,1,cv2.LINE_AA)
    for name,a in [("checker",checker),("stripe-pattern",stripes),("screen",screen)]:
        yield name,a
    if photos:
        paths = sorted(Path(photos).glob("*.png"))
        # Stable subset of local system-supplied reference photos; do not export them.
        for index in np.linspace(0,len(paths)-1,min(5,len(paths)),dtype=int):
            a=cv2.imread(str(paths[index]),0)
            if a is not None:yield f"photo-{int(index)}",cv2.resize(a,(w,h),interpolation=cv2.INTER_AREA)


def h264(a,qp):
    h,w=a.shape
    encoded=subprocess.run(["ffmpeg","-v","error","-f","rawvideo","-pix_fmt","gray",
        "-s",f"{w}x{h}","-r","30","-i","pipe:0","-frames:v","1","-c:v","libx264",
        "-pix_fmt","yuv420p","-qp",str(qp),"-threads","1","-f","h264","pipe:1"],
        input=a.tobytes(),stdout=subprocess.PIPE,check=True).stdout
    decoded=subprocess.run(["ffmpeg","-v","error","-f","h264","-i","pipe:0","-frames:v","1",
        "-f","rawvideo","-pix_fmt","gray","pipe:1"],input=encoded,stdout=subprocess.PIPE,check=True).stdout
    return np.frombuffer(decoded,np.uint8).reshape(h,w)


def probe(photos=None, include_h264=True):
    if include_h264 and not shutil.which("ffmpeg"):
        raise ValueError("ffmpeg/libx264 required, use --jpeg-only to skip")
    suite=DetectorSuite(include_quality=False)
    rows=[]
    for name,src in images(photos):
        variants=[("original",src)]
        for quality in (90,30,5):
            ok,encoded=cv2.imencode(".jpg",src,[cv2.IMWRITE_JPEG_QUALITY,quality])
            if not ok:raise ValueError("JPEG encode failed")
            variants.append((f"JPEG{quality}",cv2.imdecode(encoded,0)))
        if include_h264:
            variants.extend((f"H264-QP{qp}",h264(src,qp)) for qp in (18,32,48))
        for variant,a in variants:
            suite.reset()
            out=suite.check(a)
            compare=compare_reference(a,src)
            routing=route_known_reference(out["findings"],["blockiness","stripes"],compare)
            rows.append(dict(source=name,codec=variant,reference=asdict(compare),
                             spatial_status={f["name"]:f["status"] for f in out["findings"][:2]},
                             block_excess=out["features"]["block_excess"],
                             stripe_evidence=out["features"]["stripe_evidence"],
                             exact_reference_route=routing["action"],reference_explained=routing["reference_explained"]))
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--photos",help="optional directory of local reference PNGs")
    p.add_argument("--jpeg-only",action="store_true")
    p.add_argument("--out",required=True)
    args=p.parse_args()
    rows=probe(args.photos,not args.jpeg_only)
    Path(args.out).write_text(json.dumps(rows,indent=2,allow_nan=False)+"\n")
    for codec in dict.fromkeys(x["codec"] for x in rows):
        data=[x for x in rows if x["codec"]==codec]
        print(codec,len(data),"raw block flags",sum(x["spatial_status"]["blockiness"]=="fail" for x in data),
              "raw stripe flags",sum(x["spatial_status"]["stripes"]=="fail" for x in data),
              "reference mismatch",sum(x["exact_reference_route"]!="accept" for x in data),
              "mean MAE",round(sum(x["reference"]["mae"] for x in data)/len(data),3))


if __name__=="__main__":main()
