"""Bounded CPU benchmark. Run from the project root with python -m ipl.train."""

import io
import json
import platform
import tempfile
import time
import uuid
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from .cricket import CONTEXT, NUMERIC, FEATURE_VERSION
from .data import ROOT, current, digest, publish_json, write_json
from .evaluation import detail, diagnostics, partitions, probability, scores

SEED = 42
FULL = list(CONTEXT + NUMERIC)
CORE = [
    "target",
    "runs_required",
    "wickets_remaining",
    "balls_remaining",
    "required_run_rate",
    "recent_runs",
    "recent_wickets",
]
PLANS = {
    "constant": [({}, FULL)],
    "logistic": [({"class_weight": w}, FULL) for w in (None, "balanced")] + [({}, CORE)],
    "forest": [({"max_depth": depth}, FULL) for depth in (8, 13)],
    "boost": [({"max_leaf_nodes": leaves}, FULL) for leaves in (7, 15)]
    + [({"max_leaf_nodes": 7}, cols) for cols in (CORE, CORE[:-2], list(CONTEXT) + CORE)],
}


def estimator(family, options, cols):
    constructors = {
        "constant": lambda: DummyClassifier(strategy="prior"),
        "logistic": lambda: LogisticRegression(max_iter=1000, random_state=SEED, **options),
        "forest": lambda: RandomForestClassifier(
            n_estimators=80, min_samples_leaf=16, random_state=SEED, n_jobs=2, **options
        ),
        "boost": lambda: HistGradientBoostingClassifier(
            max_iter=100, learning_rate=0.08, early_stopping=False, random_state=SEED, **options
        ),
    }
    numeric = Pipeline(
        [
            ("as_float", FunctionTransformer(np.asarray, kw_args={"dtype": float})),
            ("impute", SimpleImputer(strategy="constant", fill_value=0, keep_empty_features=True)),
            ("scale", StandardScaler()),
        ]
    )
    prep = ColumnTransformer(
        [
            ("numeric", numeric, [c for c in cols if c in NUMERIC]),
            (
                "context",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                [c for c in cols if c in CONTEXT],
            ),
        ]
    )
    return Pipeline([("features", prep), ("model", constructors[family]())])


def ranking(record):
    return record["brier"], record["log_loss"], record.get("bytes", 0)


def benchmark(data, dataset):
    split = partitions(data)
    train, tune, cal, select, test = [
        split[k] for k in ("train", "tune", "calibrate", "select", "test")
    ]
    fit = pd.concat([train, tune])
    tuning, selection = [], []
    best, best_model = None, None
    baseline = None
    for family, plans in PLANS.items():
        trials = []
        for options, cols in plans:
            t = time.perf_counter()
            model = estimator(family, options, cols).fit(train[FULL], train.label)
            trials.append(
                dict(
                    family=family,
                    options=options,
                    features=cols,
                    seconds=time.perf_counter() - t,
                    **scores(tune, probability(model, tune[FULL])),
                )
            )
        tuning.extend(trials)
        preferred = min(trials, key=ranking)
        t = time.perf_counter()
        raw = estimator(family, preferred["options"], preferred["features"]).fit(
            fit[FULL], fit.label
        )
        refit_seconds = time.perf_counter() - t
        training_scores = scores(fit, probability(raw, fit[FULL]))
        for method in ["raw"] if family == "constant" else ["raw", "sigmoid", "isotonic"]:
            model = raw
            if method != "raw":
                model = CalibratedClassifierCV(FrozenEstimator(raw), method=method, ensemble=False)
                model.fit(cal[FULL], cal.label)
            p = probability(model, select[FULL])
            buf = io.BytesIO()
            joblib.dump(model, buf, compress=3)
            trial = dict(
                family=family,
                method=method,
                options=preferred["options"],
                features=preferred["features"],
                bytes=buf.tell(),
                refit_seconds=refit_seconds,
                raw_fit_scores=training_scores,
                estimator_parameters=raw["model"].get_params(),
                validation_metrics=detail(select, p, True),
                **scores(select, p),
            )
            selection.append(trial)
            if best is None or ranking(trial) < ranking(best):
                best, best_model = trial, model
            if family == "constant":
                baseline = model
        print("Finished", family, flush=True)
    # Model, hyperparameters, features and calibration are fixed before this point.
    p = probability(best_model, test[FULL])
    base_p = probability(baseline, test[FULL])
    unfamiliar = {}
    for column in CONTEXT:
        mask = ~test[column].isin(fit[column])
        unfamiliar[column] = dict(
            categories=sorted(test.loc[mask, column].unique()),
            rows=int(mask.sum()),
            matches=test.loc[mask, "match_id"].nunique(),
            scores=scores(test[mask], p[mask]) if mask.any() else None,
        )
    result = {
        "dataset": dataset,
        "seed": SEED,
        "threshold": 0.5,
        "selected": best,
        "tuning": tuning,
        "selection": selection,
        "test_match_balanced": detail(test, p, True),
        "test_state_weighted": detail(test, p, False),
        "baseline_match_balanced": detail(test, base_p, True),
        "diagnostics": diagnostics(test, p, base_p),
        "partitions": {
            k: dict(
                rows=len(v),
                matches=v.match_id.nunique(),
                dates=[v.date.min(), v.date.max()],
                positive_states=int(v.label.sum()),
                positive_matches=int(v.groupby("match_id").label.first().sum()),
            )
            for k, v in split.items()
        },
        "future_reserved_rows": int((pd.to_datetime(data.date).dt.year > 2026).sum()),
        "versions": {
            p: version(p)
            for p in ("scikit-learn", "numpy", "pandas", "joblib", "scipy", "threadpoolctl")
        },
        "python": platform.python_version(),
        "feature_version": FEATURE_VERSION,
        "test_unseen_context": unfamiliar,
    }
    return best_model, result


def main():
    folder, meta = current(ROOT / "data")
    data = pd.read_csv(folder / "states.csv", dtype={"season": str})
    start = time.perf_counter()
    with threadpool_limits(limits=2):
        model, report = benchmark(data, meta["dataset_id"])
        generation = uuid.uuid4().hex
        root = ROOT / "model"
        base = root / "generations"
        base.mkdir(exist_ok=True, parents=True)
        with tempfile.TemporaryDirectory(dir=base) as temp:
            stage = Path(temp) / "bundle"
            stage.mkdir()
            artifact = stage / "estimator.joblib"
            joblib.dump(model, artifact, compress=3)
            reloaded = joblib.load(artifact)
            sample = data[FULL].iloc[:32]
            np.testing.assert_array_equal(probability(model, sample), probability(reloaded, sample))
            one = sample.iloc[:1]
            times = []
            for _ in range(50):
                tick = time.perf_counter()
                probability(reloaded, one)
                times.append((time.perf_counter() - tick) * 1000)
            report.update(
                seconds=time.perf_counter() - start,
                bytes=artifact.stat().st_size,
                inference_median_ms=float(np.median(times)),
                artifact_sha256=digest(artifact),
            )
            write_json(stage / "report.json", report)
            stage.rename(base / generation)
        publish_json(root / "current.json", {"generation": generation})
    print(
        json.dumps(
            {
                k: report[k]
                for k in (
                    "selected",
                    "test_match_balanced",
                    "seconds",
                    "bytes",
                    "inference_median_ms",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
