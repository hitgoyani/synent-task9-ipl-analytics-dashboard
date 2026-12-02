"""Version-aware loading and deterministic results for manual snapshots."""

import json
from importlib.metadata import version

import joblib
import pandas as pd
from threadpoolctl import threadpool_limits

from .cricket import FEATURE_VERSION, features
from .data import digest
from .evaluation import probability


def load_bundle(folder, dataset_id):
    report = json.loads((folder / "report.json").read_text())
    if dataset_id != report["dataset"] or report["feature_version"] != FEATURE_VERSION:
        raise ValueError(
            "The model belongs to another dataset or feature version. Run python -m ipl.train."
        )
    for package, trained_version in report["versions"].items():
        if version(package) != trained_version:
            raise ValueError(
                f"Install {package}=={trained_version} or train a model in this environment."
            )
    artifact = folder / "estimator.joblib"
    if digest(artifact) != report["artifact_sha256"]:
        raise ValueError("Model checksum mismatch. Run python -m ipl.train.")
    return joblib.load(artifact)


def predict(state, bat, bowl, venue, model):
    if state.status != "live":
        return {"result": state.status}
    row = features(state, bat, bowl, venue)
    with threadpool_limits(limits=2):
        p = float(probability(model, pd.DataFrame([row]))[0])
    return {"result": "live", "chasing": p, "defending": 1 - p}
