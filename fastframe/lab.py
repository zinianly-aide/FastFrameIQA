"""Offline rule search and evaluation. Never reads test records during calibration."""
import argparse
from collections import Counter
from dataclasses import replace
import hashlib
from itertools import combinations, product
import json
import math
from pathlib import Path

import cv2
import numpy as np

from .features import ArtifactFeatures
from .fixtures import records
from .rules import Rule, Term, load_rules, save_rules


# Feature candidates increase with anomaly severity. Add new detectors by
# supplying a JSON spec with name -> candidate feature names.
DEFAULT_SPEC = {
    "blockiness": ["block_evidence", "block_ratio", "block_excess"],
    "stripes": ["stripe_evidence", "stripe_amplitude", "stripe_periodicity", "stripe_coherence"],
    "flicker": ["flicker_evidence", "flicker_amplitude", "flicker_alternation"],
}


def write_jsonl(path, rows):
    with Path(path).open("w", encoding="utf8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def read_jsonl(path):
    with Path(path).open(encoding="utf8") as f:
        return [json.loads(line) for line in f if line.strip()]


def validate(rows, split):
    if not rows:
        raise ValueError("dataset empty")
    ids = set()
    for r in rows:
        if r["split"] != split or not isinstance(r["id"], str) or not r["id"] or not isinstance(r["group"], str) or not r["group"]:
            raise ValueError(f"expected only {split} records with nonempty id/group")
        if r["id"] in ids:
            raise ValueError("duplicate record id")
        ids.add(r["id"])
        if not isinstance(r["features"], dict) or not isinstance(r["labels"], dict):
            raise ValueError("features and labels must be objects")
        if any(type(v) is not bool for v in r["labels"].values()):
            raise ValueError("labels must be boolean; omit unlabelled detectors")
    return rows


def labeled(rows, name):
    return [row for row in rows if name in row["labels"]]


def summarize(rule, rows):
    c = Counter()
    groups = {True: set(), False: set()}
    for row in labeled(rows, rule.name):
        positive = row["labels"][rule.name]
        groups[positive].add(row["group"])
        status = rule.check(row["features"]).status
        c[{True: {"fail": "tp", "pass": "fn", "unknown": "unknown_positive"},
           False: {"fail": "fp", "pass": "tn", "unknown": "unknown_negative"}}[positive][status]] += 1
    p = c["tp"] + c["fn"] + c["unknown_positive"]
    n = c["tn"] + c["fp"] + c["unknown_negative"]
    total = p + n
    return dict(**{k: c[k] for k in ("tp", "fp", "tn", "fn", "unknown_positive", "unknown_negative")},
                positives=p, negatives=n, positive_groups=len(groups[True]), negative_groups=len(groups[False]),
                recall=c["tp"] / p if p else None,
                false_positive_rate=c["fp"] / n if n else None,
                precision=c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else None,
                coverage=(total - c["unknown_positive"] - c["unknown_negative"]) / total if total else None)


def _thresholds(rows, feature):
    values = sorted({float(v) for r in rows if isinstance(v := r["features"].get(feature), (int, float))
                     and math.isfinite(v) and v >= 0})
    if not values or values[-1] <= 0:
        return []
    # Search midpoints only, using training data. Geometric midpoint gives
    # a useful relative margin when evidence spans several orders of magnitude.
    if len(values) > 25:
        values = [values[int(i)] for i in np.linspace(0, len(values) - 1, 25)]
    thresholds = [math.sqrt(a * b) if a > 0 else b / 2 for a, b in zip(values, values[1:])]
    thresholds += [values[-1] * 1.1, next(v for v in values if v > 0) * .5]
    return sorted({v for v in thresholds if v > 0})


def _gate(m, limits):
    return (m["recall"] is not None and m["false_positive_rate"] is not None
            and m["recall"] >= limits["recall"]
            and m["false_positive_rate"] <= limits["fpr"]
            and m["coverage"] >= limits["coverage"])


def _rank(rule, rows, m, limits):
    # Prioritize gate satisfaction, then balanced recall/FPR and coverage.
    # For equal metrics favor compact rules and a wider relative safety margin.
    distances = [abs(math.log(max(f.score, 1e-12))) for r in rows
                 if (f := rule.check(r["features"])).score is not None]
    gap = min(distances, default=0)
    recall = m["recall"] if m["recall"] is not None else 0
    fpr = m["false_positive_rate"] if m["false_positive_rate"] is not None else 1
    coverage = m["coverage"] if m["coverage"] is not None else 0
    return (_gate(m, limits), min(recall, 1 - fpr), recall - fpr, coverage, -len(rule.terms), gap)


def calibrate(train, dev, spec=DEFAULT_SPEC, *, min_recall=.95, max_fpr=.01, min_coverage=.55):
    validate(train, "train")
    validate(dev, "dev")
    if {r["group"] for r in train} & {r["group"] for r in dev}:
        raise ValueError("train/dev group leakage")
    if not all(0 <= x <= 1 for x in (min_recall, max_fpr, min_coverage)):
        raise ValueError("limits must be in [0,1]")
    limits = dict(recall=min_recall, fpr=max_fpr, coverage=min_coverage)
    rules, results = [], {}
    for name, features in spec.items():
        a, b = labeled(train, name), labeled(dev, name)
        for rows in (a, b):
            if {r["labels"][name] for r in rows} != {True, False}:
                raise ValueError(f"{name}: both classes required in both splits")
        options = {k: _thresholds(a, k) for k in features}
        # Bounded structural search: one feature or two-feature conjunction.
        candidates = []
        for feature, thresholds in options.items():
            candidates.extend(Rule(name, (Term(feature, t),)) for t in thresholds)
        for x, y in combinations(options, 2):
            xs, ys = options[x], options[y]
            xs = [xs[int(i)] for i in np.linspace(0, len(xs)-1, min(8, len(xs)))] if xs else []
            ys = [ys[int(i)] for i in np.linspace(0, len(ys)-1, min(8, len(ys)))] if ys else []
            candidates.extend(Rule(name, (Term(x, t), Term(y, u))) for t, u in product(xs, ys))
        if not candidates:
            raise ValueError(f"{name}: no usable training feature values")
        ranked = []
        for rule in candidates:
            m = summarize(rule, a)
            ranked.append((_rank(rule, a, m, limits), rule, m))
        ranked.sort(key=lambda item: item[0], reverse=True)
        shortlist = []
        for rank, rule, m in ranked[:40]:
            dm = summarize(rule, b)
            key = (_gate(m, limits) and _gate(dm, limits), *_rank(rule, b, dm, limits),
                   *rank)
            shortlist.append((key, rule, m, dm))
        _, best, tm, dm = max(shortlist, key=lambda i: i[0])
        passed = _gate(tm, limits) and _gate(dm, limits)
        rules.append(replace(best, enabled=passed))
        results[name] = dict(candidates=len(candidates), shortlisted=len(shortlist),
                             enabled=passed, selected=best.to_dict(), train=tm, dev=dm)
    return rules, {"limits": limits, "detectors": results,
                   "development_groups": sorted({r["group"] for r in train + dev})}

def evaluate(rules, rows, calibration=None):
    validate(rows, "test")
    if calibration is not None:
        if {r["group"] for r in rows} & set(calibration["development_groups"]):
            raise ValueError("calibration/test group leakage")
    return {r.name: summarize(r, rows) for r in rules}


def extract_manifest(path, out):
    """Manifest rows: id, group, split, path, labels; sequence optional.
    Sequence rows must be consecutive and frame indexes strictly increasing.
    """
    source = Path(path)
    records_out = []
    seen_streams = set()
    previous = None
    index = None
    detector = None
    for r in read_jsonl(source):
        stream = (r["split"], r["group"], r["sequence"]) if r.get("sequence") is not None else None
        if stream is None or stream != previous:
            if stream in seen_streams:
                raise ValueError("sequence rows must be consecutive")
            if stream is not None:
                seen_streams.add(stream)
            detector = ArtifactFeatures(temporal=stream is not None)
            index = None
        if stream is not None:
            k = r["frame_index"]
            if type(k) is not int or k < 0 or (index is not None and k != index + 1):
                raise ValueError("sequence frames must be consecutive with nonnegative integer indices")
            index = k
        image = cv2.imread(str(source.parent / r["path"]), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"cannot decode {r['path']}")
        records_out.append({k: r[k] for k in ("id", "group", "split", "labels")} |
                           {"features": detector.extract(image)})
        previous = stream
    split = records_out[0]["split"] if records_out else ""
    if split not in ("train", "dev", "test"):
        raise ValueError("invalid manifest split")
    validate(records_out, split)
    write_jsonl(out, records_out)


def _hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("synth", help="generate separate synthetic feature sets")
    gen.add_argument("directory")
    gen.add_argument("--groups", type=int, default=24)
    ext = sub.add_parser("extract", help="extract features from one split manifest")
    ext.add_argument("manifest")
    ext.add_argument("out")
    cal = sub.add_parser("calibrate")
    cal.add_argument("--train", required=True)
    cal.add_argument("--dev", required=True)
    cal.add_argument("--out", required=True)
    cal.add_argument("--report", required=True)
    cal.add_argument("--spec")
    cal.add_argument("--min-recall", type=float, default=.95)
    cal.add_argument("--max-fpr", type=float, default=.01)
    cal.add_argument("--min-coverage", type=float, default=.55)
    test = sub.add_parser("evaluate")
    test.add_argument("--rules", required=True)
    test.add_argument("--test", required=True)
    test.add_argument("--calibration", required=True)
    test.add_argument("--report", required=True)
    args = parser.parse_args()
    if args.command == "synth":
        directory = Path(args.directory)
        directory.mkdir(parents=True, exist_ok=True)
        for split in ("train", "dev", "test"):
            write_jsonl(directory / f"{split}.jsonl", records(split, args.groups))
    elif args.command == "extract":
        extract_manifest(args.manifest, args.out)
    elif args.command == "calibrate":
        if not all(0 <= n <= 1 for n in (args.min_recall, args.max_fpr, args.min_coverage)):
            parser.error("limits must be in [0,1]")
        spec = json.loads(Path(args.spec).read_text()) if args.spec else DEFAULT_SPEC
        rules, report = calibrate(read_jsonl(args.train), read_jsonl(args.dev), spec,
                                  min_recall=args.min_recall, max_fpr=args.max_fpr,
                                  min_coverage=args.min_coverage)
        save_rules(args.out, rules)
        report.update(train_sha256=_hash(args.train), dev_sha256=_hash(args.dev), rules_sha256=_hash(args.out))
        Path(args.report).write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
        print(json.dumps({k: v for k, v in report["detectors"].items()}, indent=2))
    elif args.command == "evaluate":
        calibration = json.loads(Path(args.calibration).read_text())
        if calibration["rules_sha256"] != _hash(args.rules):
            raise ValueError("rules changed after calibration")
        result = evaluate(load_rules(args.rules), read_jsonl(args.test), calibration)
        report = dict(rules_sha256=_hash(args.rules), test_sha256=_hash(args.test), detectors=result)
        Path(args.report).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
