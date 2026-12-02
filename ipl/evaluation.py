"""Temporal partitions, probability scoring and whole-match uncertainty."""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)


def partitions(data):
    years = pd.to_datetime(data.date, errors="raise").dt.year
    periods = {
        "train": years <= 2019,
        "tune": years.between(2020, 2021),
        "calibrate": years == 2022,
        "select": years.between(2023, 2024),
        "test": years.between(2025, 2026),
    }
    result, seen = {}, set()
    for name, mask in periods.items():
        frame = data.loc[mask]
        ids = set(frame.match_id)
        if frame.empty or ids & seen or frame.label.nunique() != 2:
            raise ValueError(f"Empty, overlapping or single-class partition: {name}")
        seen.update(ids)
        result[name] = frame
    if (
        data.groupby("match_id").date.nunique().max() != 1
        or data.duplicated(["match_id", "event_id"]).any()
    ):
        raise ValueError("Match date or event identity is inconsistent")
    return result


def probability(model, X):
    labels = list(model.classes_)
    if set(labels) != {0, 1}:
        raise ValueError("A binary regulation model must contain labels 0 and 1")
    return model.predict_proba(X)[:, labels.index(1)]


def weights(frame):
    return (1 / frame.groupby("match_id").match_id.transform("size")).to_numpy()


def scores(frame, p, balanced=True):
    w = weights(frame) if balanced else None
    y = frame.label.to_numpy()
    return {
        "brier": float(np.average((p - y) ** 2, weights=w)),
        "log_loss": float(log_loss(y, np.column_stack((1 - p, p)), labels=[0, 1], sample_weight=w)),
    }


def detail(frame, p, balanced):
    w = weights(frame) if balanced else None
    y = frame.label.to_numpy()
    pred = p >= 0.5
    result = scores(frame, p, balanced)
    result.update(
        roc_auc=float(roc_auc_score(y, p, sample_weight=w)) if len(set(y)) == 2 else None,
        accuracy=float(accuracy_score(y, pred, sample_weight=w)),
        precision=float(precision_score(y, pred, sample_weight=w, zero_division=0)),
        recall=float(recall_score(y, pred, sample_weight=w, zero_division=0)),
        f1=float(f1_score(y, pred, sample_weight=w, zero_division=0)),
        confusion=confusion_matrix(y, pred, labels=[0, 1], sample_weight=w).tolist(),
    )
    return result


def diagnostics(frame, p, baseline_p):
    frame = frame.reset_index(drop=True)
    bins = pd.cut(p, np.linspace(0, 1, 11), include_lowest=True, labels=False)
    w = weights(frame)
    reliability = []
    for i in range(10):
        mask = bins == i
        if mask.any():
            reliability.append(
                dict(
                    bin=i,
                    rows=int(mask.sum()),
                    matches=int(frame[mask].match_id.nunique()),
                    forecast=float(np.average(p[mask], weights=w[mask])),
                    observed=float(np.average(frame.label[mask], weights=w[mask])),
                )
            )
    groups = {}
    phase = pd.cut(
        frame.balls_completed, [-1, 35, 89, 120], labels=["powerplay", "middle", "death"]
    )
    slices = {
        "phase": phase,
        "balls_remaining": pd.cut(frame.balls_remaining, [0, 12, 30, 60, 90, 120]),
        "required_rate": pd.cut(frame.required_run_rate, [0, 6, 9, 12, np.inf]),
        "wickets_remaining": pd.cut(frame.wickets_remaining, [0, 3, 6, 10]),
        "season": frame.season,
        "batting_team": frame.batting_team,
        "venue": frame.venue,
        "zero_balls": frame.balls_completed.eq(0),
    }
    for name, groupspec in slices.items():
        groups[name] = {}
        for group, sub in frame.groupby(groupspec, observed=True):
            n = sub.match_id.nunique()
            if name in {"batting_team", "venue"} and n < 10:
                continue
            groups[name][str(group)] = dict(rows=len(sub), matches=n, **scores(sub, p[sub.index]))
    eps = np.finfo(float).eps
    clipped = np.clip(p, eps, 1 - eps)
    y = frame.label.to_numpy()
    losses = (
        pd.DataFrame(
            {
                "match": frame.match_id,
                "brier": (p - y) ** 2,
                "log_loss": -np.where(y, np.log(clipped), np.log1p(-clipped)),
                "brier_gain": (baseline_p - y) ** 2 - (p - y) ** 2,
            }
        )
        .groupby("match")
        .mean()
    )
    rng = np.random.default_rng(42)
    boot = losses.to_numpy()[rng.integers(len(losses), size=(1000, len(losses)))].mean(axis=1)
    return dict(
        reliability=reliability,
        groups=groups,
        bootstrap_95={
            name: np.quantile(boot[:, i], [0.025, 0.975]).tolist()
            for i, name in enumerate(losses.columns)
        },
    )
