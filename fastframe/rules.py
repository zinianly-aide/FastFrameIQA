"""Versioned, inspectable rules. All terms are anomaly-increasing measurements."""
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path


@dataclass(frozen=True)
class Term:
    feature: str
    threshold: float

    def __post_init__(self):
        if not isinstance(self.feature, str) or not self.feature or not math.isfinite(self.threshold) or self.threshold <= 0:
            raise ValueError("term needs feature and positive finite threshold")


@dataclass(frozen=True)
class Finding:
    name: str
    status: str
    score: float | None
    evidence: dict

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class Rule:
    name: str
    terms: tuple[Term, ...]
    margin: float = .1
    enabled: bool = True

    def __post_init__(self):
        if not self.name or not self.terms or not 0 <= self.margin < 1:
            raise ValueError("invalid rule")

    def check(self, metrics):
        evidence = {}
        ratios = []
        for t in self.terms:
            v = metrics.get(t.feature)
            valid = isinstance(v, (int, float)) and math.isfinite(v)
            evidence[t.feature] = {"value": v if valid else None, "threshold": t.threshold}
            if valid:
                ratios.append(v / t.threshold)
        if not self.enabled or len(ratios) != len(self.terms):
            return Finding(self.name, "unknown", None, evidence)
        # Conjunction: every term must support the finding. The margin is
        # an uncertainty band below the calibrated threshold, not probability.
        score = min(ratios)
        status = "fail" if score >= 1 else ("unknown" if score >= 1 - self.margin else "pass")
        return Finding(self.name, status, score, evidence)

    def to_dict(self):
        return asdict(self)


def save_rules(path, rules):
    Path(path).write_text(json.dumps({"schema": 1, "rules": [r.to_dict() for r in rules]},
                                     indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def load_rules(path):
    value = json.loads(Path(path).read_text())
    if value.get("schema") != 1:
        raise ValueError("unsupported rule schema")
    rules = [Rule(name=r["name"], terms=tuple(Term(**t) for t in r["terms"]),
                  margin=r["margin"], enabled=r["enabled"]) for r in value["rules"]]
    if len({r.name for r in rules}) != len(rules):
        raise ValueError("duplicate rule name")
    return rules


class RuleDetector:
    """Composable stateless rule evaluator; no external runtime model."""

    def __init__(self, rules):
        self.rules = tuple(rules)

    def check(self, features):
        return [r.check(features) for r in self.rules]
