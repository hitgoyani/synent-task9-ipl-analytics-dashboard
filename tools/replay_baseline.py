"""Read-only reconstruction of the saved Task 9 notebook baseline."""

import io
import json
import re
import time
import zipfile
from collections import deque
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score


def main():
    root = Path(__file__).resolve().parents[1]
    notebook = root / "notebook/ipl_live_win_predictor.ipynb"
    cells = json.loads(notebook.read_text(encoding="utf8"))["cells"]
    # Execute only the historical functions, never notebook download, cache or save cells.
    env = dict(re=re, json=json, deque=deque, time=time)
    exec("".join(cells[6]["source"]), env)
    exec("".join(cells[8]["source"]).split("try:\n", 1)[0], env)
    start = time.perf_counter()
    with zipfile.ZipFile(root / "data/ipl_json.zip") as archive:

        def open_member(path, *args, **kwargs):
            return io.TextIOWrapper(archive.open(path.name), encoding="utf8")

        env["open"] = open_member
        fresh = pd.DataFrame(
            row
            for name in sorted(archive.namelist())
            if re.fullmatch(r"[0-9]+\.json", name)
            for row in env["flatten_match"](Path(name))
        )
    seconds = time.perf_counter() - start
    cache = pd.read_parquet(root / "data/chase_dataset.parquet")
    pd.testing.assert_frame_equal(fresh, cache, check_exact=True, check_dtype=False)
    model = joblib.load(root / "model/model.pkl")
    test = cache[cache.season.isin(["2025", "2026"])]
    p = model.predict_proba(test[list(model.feature_names_in_)])[:, list(model.classes_).index(1)]
    print(
        json.dumps(
            dict(
                states=len(cache),
                matches=cache.match_id.nunique(),
                parse_seconds=seconds,
                terminal=int(((cache.current_wickets >= 10) | (cache.balls_remaining <= 0)).sum()),
                early_momentum_disagreements=int(
                    (
                        (cache.balls_completed <= 30)
                        & (cache.current_runs != cache.runs_last_30_legal_deliveries)
                    ).sum()
                ),
                test_rows=len(p),
                accuracy=accuracy_score(test.target_label, p >= 0.5),
                roc_auc=roc_auc_score(test.target_label, p),
                brier=brier_score_loss(test.target_label, p),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
