"""Shared fixtures. The model is trained once per session into a temp dir."""

import pytest

from healthtrack.ml.model import SymptomModel
from healthtrack.ml.training import train_and_evaluate


@pytest.fixture(scope="session")
def trained(tmp_path_factory):
    out = tmp_path_factory.mktemp("model")
    model_path, metrics_path = out / "model.joblib", out / "metrics.json"
    report = train_and_evaluate(model_path=model_path, metrics_path=metrics_path)
    return {"model_path": model_path, "metrics_path": metrics_path, "report": report}


@pytest.fixture(scope="session")
def model(trained):
    return SymptomModel.load(trained["model_path"])
