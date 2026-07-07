from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class MetricTheory:
    kind: Literal["scoring_rule", "diagnostic"]
    elicit: str
    strictness: Literal["none", "proper", "strictly_proper"]
    relative_to: str | None = None
    strict_under: str | None = None
    prediction_type: str | None = None
    notes: str | None = None


def metric_metadata(**kwargs):
    theory = MetricTheory(**kwargs)

    def decorator(func):
        func.metric_theory = theory
        return func

    return decorator
