"""Adaptive follow-up questions that help separate the leading conditions.

Heuristic: for the top few predicted conditions, a symptom is a good question
when P(symptom | condition) differs a lot between them (max minus min). A "yes"
then moves probability toward the condition that expects it. This is cheaper to
explain than expected information gain and, with Naive Bayes, picks the same
kind of symptom: one strongly tied to some leading conditions but not others.

State is kept in the form (hidden fields), never in server memory.
"""

from __future__ import annotations

from collections.abc import Mapping

from healthtrack.ml.model import Prediction, SymptomModel
from healthtrack.symptoms import normalize

MAX_QUESTIONS = 3
CONDITIONS_TO_SEPARATE = 3


def suggest_followups(
    model: SymptomModel,
    predictions: list[Prediction],
    entered: list[str],
    ruled_out: list[str],
    limit: int = MAX_QUESTIONS,
) -> list[str]:
    """Symptoms not yet entered or ruled out that best separate the top conditions.

    Returns [] when there is only one candidate: there is nothing to separate.
    """
    conditions = [p.condition for p in predictions[:CONDITIONS_TO_SEPARATE]]
    if len(conditions) < 2:
        return []
    likelihoods = model.symptom_likelihoods(conditions)
    if likelihoods is None:
        return []

    spread = likelihoods.max(axis=0) - likelihoods.min(axis=0)
    skip = set(entered) | set(ruled_out)
    candidates = [i for i, symptom in enumerate(model.symptoms) if symptom not in skip and spread[i] > 0]
    candidates.sort(key=lambda i: spread[i], reverse=True)
    return [model.symptoms[i] for i in candidates[:limit]]


def parse_ruled_out(raw: str | None, vocabulary: frozenset[str]) -> list[str]:
    """Read the hidden ruled-out field, keeping only known symptom names (order kept, no duplicates)."""
    terms = (normalize(term) for term in (raw or "").split(","))
    return list(dict.fromkeys(term for term in terms if term in vocabulary))


def apply_answer(form: Mapping[str, str], vocabulary: frozenset[str]) -> tuple[str, list[str]]:
    """Fold a Yes/No answer into the submitted symptoms and ruled-out list.

    "Yes" appends the symptom to the symptom text (validated later as usual);
    "No" adds it to the ruled-out list. Answers outside the vocabulary are ignored.
    """
    raw = form.get("symptoms", "")
    ruled_out = parse_ruled_out(form.get("ruled_out"), vocabulary)

    yes = normalize(form.get("answer_yes", ""))
    if yes in vocabulary:
        raw = f"{raw}, {yes}" if raw.strip() else yes
        ruled_out = [term for term in ruled_out if term != yes]

    no = normalize(form.get("answer_no", ""))
    if no in vocabulary and no not in ruled_out:
        ruled_out.append(no)
    return raw, ruled_out
