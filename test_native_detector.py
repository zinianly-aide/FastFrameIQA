"""Native-only backend parity, reference guard and C ABI lifecycle tests."""
import ctypes as C
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np

from fastframe import DetectorSuite, DEFAULT_RULES
from fastframe.native_detector import NativeDetector, FIELDS
from fastframe.reference import compare_reference, route_known_reference
from fastframe.rules import Rule, Term, save_rules
from tools.validate_native import synthetic, expected


class ReferenceTests(unittest.TestCase):
    def test_patterns_and_difference(self):
        y,x=np.indices((256,384))
        clean=(((x//8+y//8)%2)*150+45).astype(np.uint8)
        suite=DetectorSuite(include_quality=False)
        findings=suite.check(clean)["findings"]
        self.assertEqual(findings[0]["status"],"fail")
        match=compare_reference(clean,clean)
        self.assertTrue(match.within())
        result=route_known_reference(findings,["blockiness","stripes"],match)
        self.assertEqual(result["action"],"accept")
        self.assertEqual(result["reference_explained"],["blockiness"])
        self.assertEqual(findings[0]["status"],"fail")
        damaged=clean.copy();damaged[:32,:32]=128
        diff=compare_reference(damaged,clean)
        self.assertGreater(diff.max_tile_mae,60)
        self.assertFalse(diff.within(max_mae=3,max_peak=255,max_changed16=.02,max_tile_mae=5))
        result=route_known_reference(suite.check(damaged)["findings"],["blockiness","stripes"],diff,ambiguous=["blockiness"])
        self.assertNotEqual(result["action"],"accept")
        self.assertIn("reference_mismatch",result["review"])
        with self.assertRaises(ValueError):
            compare_reference(clean,clean[:100])

    def test_alpha_ignored(self):
        a=np.zeros((8,8,4),np.uint8);b=a.copy();b[:,:,3]=255
        self.assertTrue(compare_reference(a,b).within())
        b[0,0,2]=255
        r=compare_reference(a,b)
        self.assertEqual(r.peak,255)
        self.assertAlmostEqual(r.changed16,1/64)


@unittest.skipUnless(shutil.which("c++") and sys.platform in ("darwin","linux"),"C++ compiler required")
class FullNativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory()
        root=Path(__file__).resolve().parent
        cls.library=Path(cls.temp.name)/("detector.dylib" if sys.platform=="darwin" else "detector.so")
        subprocess.run(["c++","-O3","-std=c++17","-fPIC","-dynamiclib" if sys.platform=="darwin" else "-shared",
                        str(root/"native/detector.cpp"),str(root/"native/profiles.cpp"),"-o",str(cls.library)],check=True)
    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_full_corpus_parity(self):
        p=DetectorSuite(temporal=True,freeze_after=3)
        with NativeDetector(self.library,temporal=True,freeze_after=3) as n:
            n.load_rules(DEFAULT_RULES)
            for name,a,reset in synthetic():
                if reset:p.reset();n.reset()
                x=p.check(a);y=n.check(a)
                with self.subTest(case=name):
                    self.assertLessEqual(abs(x["quality"]["score"]-y["quality"]["score"]),1)
                    for k in ("grade","reasons","repeated","suspected_freeze"):
                        self.assertEqual(x["quality"][k],y["quality"][k])
                    self.assertEqual({z["name"]:z["status"] for z in x["findings"]},y["statuses"])
                    for k in ("block_excess","stripe_evidence","flicker_evidence"):
                        a1,b1=x["features"][k],y["features"][k]
                        if a1 is None:self.assertIsNone(b1)
                        else:self.assertAlmostEqual(a1,b1,places=5)

    def test_buffer_validation_lifecycle_and_stride(self):
        with NativeDetector(self.library) as n:
            a=np.zeros((40,60),np.uint8)
            buf=np.full((40,65),255,np.uint8);buf[:,:60]=a
            out=(C.c_double*len(FIELDS))()
            lib=n.lib
            self.assertEqual(lib.ff_analyze(n.handle,buf.ctypes.data,buf.nbytes,60,40,65,1,out,len(out)),0)
            self.assertEqual(out[0],0)
            self.assertEqual(out[1],1)
            self.assertEqual(lib.ff_analyze(n.handle,buf.ctypes.data,5,60,40,65,1,out,len(out)),-1)
            with self.assertRaises(ValueError):n.check(np.zeros((7,7),np.uint8))
            n.reset()
        with self.assertRaises(RuntimeError):n.check(a)

    def test_reference_and_custom_rules(self):
        rng=np.random.default_rng(99)
        a=rng.integers(0,256,(67,83,4),dtype=np.uint8);b=a.copy()
        b[6:17,9:24,1]=0
        with NativeDetector(self.library) as n:
            r=n.compare_reference(a,b)
            q=compare_reference(a,b)
            for k in ("mae","peak","changed16","max_tile_mae"):
                self.assertAlmostEqual(getattr(r,k),getattr(q,k),places=10)
            a1=cv2.cvtColor(a,cv2.COLOR_BGRA2GRAY)
            rules=[Rule("blockiness",(Term("block_excess",.00001),Term("block_ratio",.00001)),enabled=False),
                   Rule("stripes",(Term("stripe_amplitude",.00001),Term("stripe_coherence",.00001))),
                   Rule("flicker",(Term("flicker_evidence",1),))]
            path=Path(self.temp.name)/"custom.json";save_rules(path,rules)
            n.load_rules(path)
            p=DetectorSuite(path,include_quality=False)
            self.assertEqual(n.check(a1)["statuses"],{f["name"]:f["status"] for f in p.check(a1)["findings"]})
            n.set_thresholds(1,1,1)
            n.load_rules(DEFAULT_RULES)

    def test_rgb_consistency(self):
        bgr=np.random.default_rng(77).integers(0,256,(257,383,3),dtype=np.uint8)
        with NativeDetector(self.library,order="BGR") as b,NativeDetector(self.library,order="RGB") as r:
            self.assertEqual(b.check(bgr),r.check(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)))


if __name__=="__main__":unittest.main()
