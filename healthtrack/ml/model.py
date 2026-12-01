"""Inference wrapper around the trained scikit-learn estimator."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np

# Conditions below this probability are not worth showing.
DISPLAY_FLOOR = 0.05
# If even the best condition is below this, we decline to suggest anything.
MIN_TOP_CONFIDENCE = 0.20
DEFAULT_TOP_K = 5


class PredictionError(Exception):
    """Base class for errors the UI can show to the user."""


class UnrecognisedSymptomsError(PredictionError):
    """None of the supplied symptoms exist in the model's vocabulary."""


class NoPredictionError(PredictionError):
    """The model is not confident enough to suggest any condition."""


@dataclass(frozen=True)
class Prediction:
    condition: str
    confidence: float  # probability in [0, 1]


class SymptomModel:
    """A trained estimator plus the symptom vocabulary it was trained on."""

    def __init__(self, estimator, symptoms: list[str]):
        self._estimator = estimator
        self.symptoms = list(symptoms)
        self._index = {symptom: i for i, symptom in enumerate(self.symptoms)}

    @property
    def vocabulary(self) -> frozenset[str]:
        return frozenset(self._index)

    @property
    def conditions(self) -> list[str]:
        return [str(c) for c in self._estimator.classes_]

    def vectorize(self, symptoms: Iterable[str]) -> np.ndarray:
        """Return a (1, n_symptoms) binary row; unknown symptoms are ignored."""
        row = np.zeros((1, len(self.symptoms)), dtype=float)
        for symptom in symptoms:
            idx = self._index.get(symptom)
            if idx is not None:
                row[0, idx] = 1.0
        return row

    def predict(self, symptoms: Iterable[str], top_k: int = DEFAULT_TOP_K) -> list[Prediction]:
        """Rank likely conditions with confidence scores.

        Raises:
            UnrecognisedSymptomsError: no supplied symptom is in the vocabulary.
            NoPredictionError: the best candidate is below MIN_TOP_CONFIDENCE.
        """
        symptoms = list(symptoms)
        row = self.vectorize(symptoms)
        if not row.any():
            raise UnrecognisedSymptomsError(
                "None of those symptoms are in our database yet. Try common terms such as fever, cough or headache."
            )

        probabilities = self._estimator.predict_proba(row)[0]
        ranked = sorted(
            (Prediction(str(c), float(p)) for c, p in zip(self._estimator.classes_, probabilities)),
            key=lambda pred: pred.confidence,
            reverse=True,
        )
        if not ranked or ranked[0].confidence < MIN_TOP_CONFIDENCE:
            raise NoPredictionError(
                "We could not match these symptoms to a condition with enough confidence. "
                "Try adding more symptoms, or speak to a healthcare provider."
            )
        return [p for p in ranked if p.confidence >= DISPLAY_FLOOR][:top_k]

    def symptom_likelihoods(self, conditions: list[str]) -> np.ndarray | None:
        """P(symptom | condition) as one row per condition (columns follow self.symptoms).

        Returns None for estimators without per-feature log probabilities.
        """
        log_probs = getattr(self._estimator, "feature_log_prob_", None)
        if log_probs is None:
            return None
        rows = [self.conditions.index(condition) for condition in conditions]
        return np.exp(log_probs[rows])

    def explain(self, symptoms: Iterable[str], condition: str) -> list[tuple[str, float]]:
        """Rank the entered symptoms by how strongly each one points to `condition`.

        Naive Bayes adds log P(symptom | condition) to a condition's score for every
        entered symptom. The contribution is that term minus the log of the average
        P(symptom | other condition): a log-likelihood ratio where > 0 means the
        symptom favours `condition` over a typical alternative. Unknown symptoms are
        ignored. Returns [] for estimators without per-feature log probabilities.
        """
        log_probs = getattr(self._estimator, "feature_log_prob_", None)
        if log_probs is None:
            return []
        conditions = self.conditions
        if condition not in conditions:
            raise ValueError(f"Unknown condition: {condition}")
        row = conditions.index(condition)
        others = np.delete(np.exp(log_probs), row, axis=0)
        ratios = log_probs[row] - np.log(others.mean(axis=0))

        pairs = [
            (symptom, float(ratios[self._index[symptom]]))
            for symptom in dict.fromkeys(symptoms)  # de-duplicate, keep order
            if symptom in self._index
        ]
        return sorted(pairs, key=lambda pair: pair[1], reverse=True)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"estimator": self._estimator, "symptoms": self.symptoms}, path)

    @classmethod
    def load(cls, path: Path) -> "SymptomModel":
        payload = joblib.load(path)
        return cls(payload["estimator"], payload["symptoms"])
