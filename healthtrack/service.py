"""Application service: ties input parsing to the model and shapes errors for the UI."""

from __future__ import annotations

from dataclasses import dataclass, field

from healthtrack.followup import FollowUp, suggest_followups
from healthtrack.ml.model import Prediction, PredictionError, SymptomModel
from healthtrack.referrals import Referral, parse_severity, recommend
from healthtrack.safety import RedFlagRule, check_red_flags
from healthtrack.symptoms import SymptomInputError, parse_symptoms

__all__ = ["CheckResult", "SymptomInputError", "run_check"]

MAX_REASONS = 3


@dataclass
class CheckResult:
    known: list[str] = field(default_factory=list)
    unknown: list[str] = field(default_factory=list)
    predictions: list[Prediction] = field(default_factory=list)
    reasons: dict[str, list[str]] = field(default_factory=dict)  # condition -> top supporting symptoms
    followups: list[FollowUp] = field(default_factory=list)  # symptoms worth asking about next
    ruled_out: list[str] = field(default_factory=list)  # symptoms the user answered "no" to
    alerts: list[RedFlagRule] = field(default_factory=list)  # urgent combinations, independent of the model
    severity: str | None = None  # what the user selected (None = not sure)
    referral: Referral | None = None  # who to see for the top condition, and how soon
    message: str | None = None  # set when no prediction could be made

    @property
    def ok(self) -> bool:
        return bool(self.predictions)

    @property
    def urgency(self) -> str:
        """Overall care level. A red flag wins even with no prediction; when nothing could be
        assessed we advise seeing a doctor rather than implying all is well."""
        if self.alerts:
            return "emergency"
        return self.referral.urgency if self.referral else "routine"


def top_reasons(model: SymptomModel, symptoms: list[str], condition: str) -> list[str]:
    """The entered symptoms that most support `condition` (positive contributions only)."""
    return [symptom for symptom, weight in model.explain(symptoms, condition) if weight > 0][:MAX_REASONS]


def run_check(
    raw: str | None, model: SymptomModel, ruled_out: list[str] | None = None, severity: str | None = None
) -> CheckResult:
    """Validate input and predict.

    Raises SymptomInputError for invalid input. Model-side failures (nothing
    recognised, low confidence) are returned as a CheckResult with a message,
    so the UI can show a graceful "no prediction" state instead of an error page.
    `ruled_out` holds symptoms the user explicitly said they do not have; they
    lower conditions where that symptom is common. Unmentioned symptoms stay neutral.
    """
    parsed = parse_symptoms(raw, model.vocabulary)
    result = CheckResult(known=parsed.known, unknown=parsed.unknown, severity=parse_severity(severity))
    result.ruled_out = [s for s in (ruled_out or []) if s not in parsed.known]
    result.alerts = check_red_flags(parsed.known)  # before the model, so it applies even if prediction fails
    try:
        result.predictions = model.predict(parsed.known, absent=result.ruled_out)
    except PredictionError as error:
        result.message = str(error)
        return result
    result.reasons = {p.condition: top_reasons(model, parsed.known, p.condition) for p in result.predictions}
    result.followups = suggest_followups(model, result.predictions, parsed.known, result.ruled_out)
    result.referral = recommend(result.predictions[0].condition, parsed.known, result.severity, bool(result.alerts))
    return result
