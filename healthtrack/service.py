"""Application service: ties input parsing to the model and shapes errors for the UI."""

from __future__ import annotations

from dataclasses import dataclass, field

from healthtrack.ml.model import Prediction, PredictionError, SymptomModel
from healthtrack.symptoms import SymptomInputError, parse_symptoms

__all__ = ["CheckResult", "SymptomInputError", "run_check"]

MAX_REASONS = 3


@dataclass
class CheckResult:
    known: list[str] = field(default_factory=list)
    unknown: list[str] = field(default_factory=list)
    predictions: list[Prediction] = field(default_factory=list)
    reasons: dict[str, list[str]] = field(default_factory=dict)  # condition -> top supporting symptoms
    message: str | None = None  # set when no prediction could be made

    @property
    def ok(self) -> bool:
        return bool(self.predictions)


def top_reasons(model: SymptomModel, symptoms: list[str], condition: str) -> list[str]:
    """The entered symptoms that most support `condition` (positive contributions only)."""
    return [symptom for symptom, weight in model.explain(symptoms, condition) if weight > 0][:MAX_REASONS]


def run_check(raw: str | None, model: SymptomModel) -> CheckResult:
    """Validate input and predict.

    Raises SymptomInputError for invalid input. Model-side failures (nothing
    recognised, low confidence) are returned as a CheckResult with a message,
    so the UI can show a graceful "no prediction" state instead of an error page.
    """
    parsed = parse_symptoms(raw, model.vocabulary)
    result = CheckResult(known=parsed.known, unknown=parsed.unknown)
    try:
        result.predictions = model.predict(parsed.known)
    except PredictionError as error:
        result.message = str(error)
        return result
    result.reasons = {p.condition: top_reasons(model, parsed.known, p.condition) for p in result.predictions}
    return result
