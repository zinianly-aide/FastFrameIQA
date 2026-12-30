import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np

from fastframe import DEFAULT_RULES, DetectorSuite
from fastframe.features import ArtifactFeatures, _profiles
from fastframe.fixtures import records, _scene, _blocks, _stripes
from fastframe.lab import calibrate, evaluate, extract_manifest, summarize, write_jsonl, read_jsonl
from fastframe.rules import Rule, Term, load_rules, save_rules
from fastframe.routing import route_findings

ROOT = Path(__file__).resolve().parent


def statuses(result):
    return {r["name"]: r["status"] for r in result["findings"]}


class ArtifactTests(unittest.TestCase):
    def setUp(self):
        self.a = _scene(np.random.default_rng(81))

    def test_spatial(self):
        q = DetectorSuite(include_quality=False)
        self.assertEqual(statuses(q.check(self.a)),
                         {"blockiness": "pass", "stripes": "pass", "flicker": "unknown"})
        for period in (8, 16):
            self.assertEqual(statuses(q.check(_blocks(self.a, period, .92, (3, 5))))["blockiness"], "fail")
        for axis in (0, 1):
            self.assertEqual(statuses(q.check(_stripes(self.a, 19, 38, axis, 1)))["stripes"], "fail")

    def test_temporal_and_reset(self):
        q = DetectorSuite(temporal=True, include_quality=False)
        for k in range(12):
            a = np.clip(self.a.astype(np.int16) + 18 * (-1)**k, 0, 255).astype(np.uint8)
            r = statuses(q.check(a))["flicker"]
            self.assertEqual(r, "unknown" if k < 8 else "fail")
        self.assertEqual(statuses(q.check(self.a[:120]))["flicker"], "unknown")
        q.reset()
        for k in range(12):
            a = np.clip(self.a.astype(np.int16) - 45 + k * 9, 0, 255).astype(np.uint8)
            r = statuses(q.check(a))["flicker"]
        self.assertNotEqual(r, "fail")
        q.reset()
        for k in range(12):
            a = np.clip(self.a.astype(np.int16) + 2 * (-1)**k, 0, 255).astype(np.uint8)
            r = statuses(q.check(a))["flicker"]
        self.assertEqual(r, "pass")

    def test_static_and_scene_cut(self):
        q = DetectorSuite(temporal=True, include_quality=False)
        for _ in range(9):
            r = statuses(q.check(self.a))
        self.assertEqual(r["flicker"], "pass")
        r = statuses(q.check(np.fliplr(self.a).copy()))
        self.assertEqual(r["flicker"], "unknown")
        self.assertEqual(statuses(DetectorSuite().check(self.a))["flicker"], "unknown")

    def test_rgb_and_dimensions(self):
        q = ArtifactFeatures()
        rng = np.random.default_rng(2)
        for h,w in [(8,8),(31,77),(65,65),(120,400)]:
            a = rng.integers(0, 256, (h,w,3), dtype=np.uint8)
            x = q.extract(a)
            y = ArtifactFeatures(order="RGB").extract(cv2.cvtColor(a, cv2.COLOR_BGR2RGB))
            self.assertEqual(x, y)
            json.dumps(x, allow_nan=False)
        for invalid in [None, np.zeros((7, 64), np.uint8), np.zeros((32,32)), np.zeros((32,32,2), np.uint8)]:
            with self.assertRaises(ValueError):
                q.extract(invalid)

    def test_uncertainty_and_rule_config(self):
        rule = Rule("test", (Term("a", 10), Term("b", 5)))
        for f, expected in [({"a": 10,"b": 6},"fail"), ({"a": 9.5,"b": 5},"unknown"),
                            ({"a": 8,"b": 6},"pass"), ({"a": 12},"unknown")]:
            self.assertEqual(rule.check(f).status, expected)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"rules.json"
            save_rules(p, [rule])
            self.assertEqual(load_rules(p), [rule])
        self.assertEqual(Rule("off", (Term("x",1),), enabled=False).check({"x":3}).status,"unknown")
        with self.assertRaises(ValueError):
            Term("x",0)

    def test_context_routing(self):
        q = DetectorSuite(include_quality=False)
        result = q.check(_blocks(self.a, 8, 1., (0,0)))
        self.assertEqual(route_findings(result["findings"], ["blockiness"])["action"], "flag")
        self.assertEqual(route_findings(result["findings"], ["blockiness"], ambiguous=["blockiness"])["action"], "review")
        self.assertEqual(route_findings(result["findings"], ["flicker"])["action"], "review")
        self.assertEqual(route_findings(q.check(self.a)["findings"], ["blockiness","stripes"])["action"], "accept")

    def test_cli(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"sample.png"
            cv2.imwrite(str(p), self.a)
            lines = subprocess.check_output([sys.executable, "-m", "fastframe", str(p)], cwd=ROOT)
            self.assertEqual(statuses(json.loads(lines)), {"blockiness":"pass","stripes":"pass","flicker":"unknown"})


class LabTests(unittest.TestCase):
    def _rows(self, split):
        out = []
        for i, (x,y,target) in enumerate([(10,10,True),(10,1,False),(1,10,False),(1,1,False)]):
            out.append(dict(id=f"{split}-{i}", group=f"{split}-{i}", split=split,
                            labels={"a": target}, features={"x":x,"y":y}))
        return out

    def test_search_conjunction(self):
        train, dev = self._rows("train"), self._rows("dev")
        rules, report = calibrate(train, dev, {"a":["x","y"]}, min_coverage=1)
        self.assertTrue(rules[0].enabled)
        self.assertEqual(len(rules[0].terms), 2)
        result = evaluate(rules, self._rows("test"), report)["a"]
        self.assertEqual((result["recall"], result["false_positive_rate"], result["coverage"]), (1,0,1))

    def test_group_leakage_and_test_partition(self):
        train, dev = self._rows("train"), self._rows("dev")
        dev[0]["group"] = train[0]["group"]
        with self.assertRaisesRegex(ValueError, "group leakage"):
            calibrate(train, dev, {"a":["x","y"]})
        with self.assertRaises(ValueError):
            calibrate(train, self._rows("test"), {"a":["x","y"]})
        test = self._rows("test")
        with self.assertRaisesRegex(ValueError, "group leakage"):
            evaluate([Rule("a",(Term("x",2),))], test,
                     {"development_groups":[test[0]["group"]]})

    def test_disabled_failed_gate(self):
        r = self._rows("train")
        d = self._rows("dev")
        for x in r+d:
            x["features"] = {"x": 2}
        rules, report = calibrate(r,d,{"a":["x"]},min_coverage=1)
        self.assertFalse(rules[0].enabled)
        self.assertFalse(report["detectors"]["a"]["enabled"])

    def test_unknown_counts(self):
        rows = self._rows("test")
        rows[0]["features"] = {}
        rows[1]["features"] = {}
        m = summarize(Rule("a",(Term("x",2),)),rows)
        self.assertEqual((m["unknown_positive"],m["unknown_negative"],m["recall"],m["coverage"]),(1,1,0,.5))

    def test_manifest_extraction(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            image = _scene(np.random.default_rng(2))
            cv2.imwrite(str(p/"sample.png"), image)
            rows = [dict(id=str(i), group="g", split="train", path="sample.png",
                         sequence="s", frame_index=i, labels={"flicker":False} if i==8 else {})
                    for i in range(9)]
            write_jsonl(p/"manifest.jsonl", rows)
            extract_manifest(p/"manifest.jsonl",p/"features.jsonl")
            got=read_jsonl(p/"features.jsonl")
            self.assertIsNone(got[0]["features"]["flicker_evidence"])
            self.assertEqual(got[-1]["features"]["flicker_evidence"],0)
            rows[-1]["frame_index"]=12
            write_jsonl(p/"manifest.jsonl", rows)
            with self.assertRaises(ValueError):
                extract_manifest(p/"manifest.jsonl", p/"features.jsonl")

    def test_fixture_group_isolation(self):
        sets = [{x["group"] for x in records(s, 2)} for s in ("train","dev","test")]
        self.assertEqual(len(set.union(*sets)),6)


class NativeTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("c++") and sys.platform in ("darwin", "linux"),"C++ compiler required")
    def test_native_parity(self):
        from fastframe.native import NativeProfiles
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/("profiles.dylib" if sys.platform=="darwin" else "profiles.so")
            subprocess.run(["c++","-O3","-std=c++17","-fPIC",
                            "-dynamiclib" if sys.platform=="darwin" else "-shared",
                            str(ROOT/"native/profiles.cpp"), "-o", str(p)], check=True)
            profile = NativeProfiles(p)
            rng=np.random.default_rng(5)
            for w in (2,3,8,9,17,320,1920):
                a=rng.integers(0,256,(64,w),dtype=np.uint8)
                for x,y in zip(_profiles(a),profile(a)):
                    np.testing.assert_array_equal(x,y)
            a=rng.integers(0,256,(256,384,3),dtype=np.uint8)
            self.assertEqual(ArtifactFeatures().extract(a),
                             ArtifactFeatures(profiles=profile).extract(a))


if __name__ == "__main__":
    unittest.main()
