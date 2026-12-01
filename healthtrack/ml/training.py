"""Train, evaluate and persist the symptom -> condition model.

Run from the project root:
    python -m healthtrack.ml.training

Three candidate classifiers are compared on a held-out test split. Because real
users only list the symptoms they *have* (not the ones they lack), the test set
is also evaluated in a "partial reporting" scenario where each symptom is
dropped at random. The winner is picked on that scenario, then refit on all data.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import BernoulliNB, MultinomialNB

from healthtrack.ml.evaluation import condition_report
from healthtrack.ml.model import SymptomModel

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_PATH = ROOT / "data" / "symptom_data.csv"
DEFAULT_MODEL_PATH = ROOT / "models" / "symptom_model.joblib"
DEFAULT_METRICS_PATH = ROOT / "models" / "metrics.json"

RANDOM_SEED = 42
TEST_SIZE = 0.2
DROP_PROBABILITY = 0.3  # chance a present symptom goes unreported in the partial-reporting test
LABEL_COLUMN = "condition"


def candidate_estimators() -> dict[str, object]:
    return {
        "MultinomialNB": MultinomialNB(alpha=1.0),
        "BernoulliNB": BernoulliNB(alpha=1.0),
        "LogisticRegression": LogisticRegression(max_iter=1000, C=1.0),
    }


def load_dataset(path: Path = DEFAULT_DATA_PATH) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load the CSV into (X, y, symptom_names). Raises on malformed data."""
    if not Path(path).exists():
        raise FileNotFoundError(f"Dataset not found at {path}. Run scripts/generate_dataset.py first.")
    frame = pd.read_csv(path)
    if LABEL_COLUMN not in frame.columns:
        raise ValueError(f"Dataset is missing the '{LABEL_COLUMN}' column.")
    symptoms = [c for c in frame.columns if c != LABEL_COLUMN]
    if not symptoms:
        raise ValueError("Dataset has no symptom columns.")
    features = frame[symptoms].to_numpy(dtype=float)
    if not np.isin(features, (0.0, 1.0)).all():
        raise ValueError("Symptom columns must be binary (0/1).")
    return features, frame[LABEL_COLUMN].to_numpy(), symptoms


def drop_symptoms(features: np.ndarray, rng: np.random.Generator, probability: float) -> np.ndarray:
    """Simulate partial reporting: randomly hide present symptoms, keeping at least one per row."""
    degraded = features.copy()
    mask = (rng.random(features.shape) < probability) & (features == 1)
    degraded[mask] = 0
    for i in np.flatnonzero(~degraded.any(axis=1)):  # restore one symptom if a row went empty
        degraded[i, rng.choice(np.flatnonzero(features[i]))] = 1
    return degraded


def _scores(estimator, x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    probabilities = estimator.predict_proba(x)
    classes = estimator.classes_
    top1 = classes[probabilities.argmax(axis=1)]
    top3 = classes[np.argsort(probabilities, axis=1)[:, -3:]]
    return {
        "accuracy": round(float(accuracy_score(y, top1)), 4),
        "top3_accuracy": round(float(np.mean([truth in row for truth, row in zip(y, top3)])), 4),
        "log_loss": round(float(log_loss(y, probabilities, labels=classes)), 4),
    }


def train_and_evaluate(
    data_path: Path = DEFAULT_DATA_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
    metrics_path: Path = DEFAULT_METRICS_PATH,
) -> dict:
    """Compare candidates, refit the best on all data, save model and metrics."""
    features, labels, symptoms = load_dataset(data_path)
    x_train, x_test, y_train, y_test = train_test_split(
        features, labels, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=labels
    )
    x_partial = drop_symptoms(x_test, np.random.default_rng(RANDOM_SEED), DROP_PROBABILITY)

    results: dict[str, dict] = {}
    fitted: dict[str, object] = {}
    for name, estimator in candidate_estimators().items():
        fitted[name] = estimator.fit(x_train, y_train)
        results[name] = {
            "full_reporting": _scores(estimator, x_test, y_test),
            "partial_reporting": _scores(estimator, x_partial, y_test),
        }

    # Choose on partial reporting (how the app is really used): lowest log loss, i.e. best-calibrated.
    best_name = min(results, key=lambda n: results[n]["partial_reporting"]["log_loss"])
    # Detailed metrics come from the train-split fit, so the test rows stay unseen.
    evaluation = {
        "model": best_name,
        "full_reporting": condition_report(fitted[best_name], x_test, y_test),
        "partial_reporting": condition_report(fitted[best_name], x_partial, y_test),
    }
    final = candidate_estimators()[best_name].fit(features, labels)
    SymptomModel(final, symptoms).save(model_path)

    report = {
        "selected_model": best_name,
        "selection_criterion": "lowest log loss under partial symptom reporting",
        "rows": int(len(labels)),
        "symptoms": len(symptoms),
        "conditions": int(len(set(labels))),
        "test_size": TEST_SIZE,
        "drop_probability": DROP_PROBABILITY,
        "seed": RANDOM_SEED,
        "sklearn_version": sklearn.__version__,
        "candidates": results,
        "evaluation": evaluation,
    }
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def ensure_model(model_path: Path = DEFAULT_MODEL_PATH) -> SymptomModel:
    """Load the saved model, training it first if it does not exist yet."""
    if not Path(model_path).exists():
        train_and_evaluate(model_path=model_path)
    return SymptomModel.load(model_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate the symptom model.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--metrics", type=Path, default=DEFAULT_METRICS_PATH)
    args = parser.parse_args()

    report = train_and_evaluate(args.data, args.model, args.metrics)
    print(f"{'model':<20}{'scenario':<20}{'acc':>7}{'top3':>7}{'logloss':>9}")
    for name, scenarios in report["candidates"].items():
        for scenario, s in scenarios.items():
            print(f"{name:<20}{scenario:<20}{s['accuracy']:>7}{s['top3_accuracy']:>7}{s['log_loss']:>9}")
    print(f"\nSelected: {report['selected_model']} ({report['selection_criterion']})")
    print(f"Saved model -> {args.model}\nSaved metrics -> {args.metrics}")


if __name__ == "__main__":
    main()
