"""Optional artifact detector suite. The original simple_iqa API is unchanged."""
from pathlib import Path

from simple_iqa import FrameQuality

from .features import ArtifactFeatures
from .rules import RuleDetector, load_rules


DEFAULT_RULES = Path(__file__).with_name("rules.json")


class DetectorSuite:
    def __init__(self, rules_path=DEFAULT_RULES, *, order="BGR", temporal=False,
                 include_quality=True, freeze_after=None, native_library=None):
        if native_library is not None:
            from .native import NativeProfiles
            profiles = NativeProfiles(native_library)
        else:
            profiles = None
        self.artifacts = ArtifactFeatures(order=order, temporal=temporal, profiles=profiles)
        self.detector = RuleDetector(load_rules(rules_path))
        self.quality = FrameQuality(order=order, freeze_after=freeze_after) if include_quality else None

    def reset(self):
        self.artifacts.reset()
        if self.quality is not None:
            self.quality.reset()

    def check(self, frame):
        features = self.artifacts.extract(frame)
        quality = self.quality.check(frame).to_dict() if self.quality is not None else None
        return {"quality": quality, "features": features,
                "findings": [r.to_dict() for r in self.detector.check(features)]}
