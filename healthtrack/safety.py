"""Rule-based red-flag check that runs beside the ML model.

The model ranks conditions by similarity to demo data; it has no notion of
urgency and can be wrong. These rules flag symptom combinations that should
send someone to urgent care whatever the model says. They are illustrative
examples for this demo, not a clinically validated triage protocol.

Rules are data: to add one, append a RedFlagRule. Every symptom must be in the
model vocabulary (a test enforces this, so a typo cannot silently disable a rule).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

URGENT_ADVICE = "Call your local emergency number or go to urgent care now. Do not wait for an appointment."


@dataclass(frozen=True)
class RedFlagRule:
    id: str
    all_of: frozenset[str]  # triggers when every one of these symptoms is entered
    message: str


RED_FLAG_RULES: tuple[RedFlagRule, ...] = (
    RedFlagRule(
        "chest-pain-breathless",
        frozenset({"chest pain", "shortness of breath"}),
        "Chest pain with shortness of breath can be a sign of a heart or lung emergency.",
    ),
    RedFlagRule(
        "fever-severe-headache",
        frozenset({"high fever", "severe headache"}),
        "A high fever with a severe headache can be a sign of a serious infection such as meningitis.",
    ),
    RedFlagRule(
        "swelling-breathless",
        frozenset({"swelling", "shortness of breath"}),
        "Swelling with shortness of breath can be a sign of a severe allergic reaction or heart problem.",
    ),
    RedFlagRule(
        "severe-headache-vision",
        frozenset({"severe headache", "blurred vision"}),
        "A severe headache with blurred vision can be a sign of a stroke or dangerously high blood pressure.",
    ),
    RedFlagRule(
        "high-fever-rash",
        frozenset({"high fever", "rash"}),
        "A high fever with a rash can be a sign of a serious infection that needs prompt assessment.",
    ),
    # Added after the vignette evaluation found these two cases under-triaged (illustrative, not clinical).
    RedFlagRule(
        "fever-severe-headache-light",
        frozenset({"fever", "severe headache", "sensitivity to light"}),
        "Fever with a severe headache and sensitivity to light can be a sign of meningitis.",
    ),
    RedFlagRule(
        "swelling-wheezing",
        frozenset({"swelling", "wheezing"}),
        "Swelling with wheezing can be a sign of a severe allergic reaction.",
    ),
)


def check_red_flags(symptoms: Iterable[str], rules: Iterable[RedFlagRule] = RED_FLAG_RULES) -> list[RedFlagRule]:
    """Return every rule whose symptoms are all present in `symptoms`."""
    entered = set(symptoms)
    return [rule for rule in rules if rule.all_of <= entered]
