import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from ipl.analytics import breakdown, stats, team_history
from ipl.cricket import ChaseState, FEATURE_VERSION, features
from ipl.data import ROOT, build, digest, write_json
from ipl.evaluation import partitions, probability, scores
from ipl.inference import load_bundle, predict
from ipl.train import CORE, FULL, estimator
from ipl.verify import verify_tables
from ipl.parser import parse_match
from test_foundation import fixture


class Analytics(unittest.TestCase):
    def test_independent_table_audit_detects_corrupt_momentum(self):
        rec, rows = parse_match("1", fixture())
        matches, states = pd.DataFrame([rec]), pd.DataFrame(rows)
        states["current_run_rate"] = pd.to_numeric(states["current_run_rate"])
        self.assertEqual(verify_tables(matches, states)["verified_live_states"], 2)
        states.loc[1, "recent_runs"] = 0
        with self.assertRaisesRegex(ValueError, "incorrect_recent_runs"):
            verify_tables(matches, states)

    def test_records_rates_history_and_samples(self):
        matches = pd.DataFrame(
            [
                dict(
                    date=f"2024-01-0{i + 1}",
                    match_id=i,
                    team1="A",
                    team2="B",
                    bowling_team="B",
                    batting_team="A",
                    venue="V",
                    outcome=o,
                    winner=w,
                    target=t,
                    first_total=t - 1,
                    chase_score=r,
                    format_status="regulation",
                )
                for i, (o, w, t, r) in enumerate(
                    [
                        ("decided", "A", 151, 155),
                        ("decided", "B", 170, 100),
                        ("tie", None, 160, 159),
                        ("no result", None, 200, 32),
                    ]
                )
            ]
        )
        history = team_history(matches, "A")
        self.assertEqual(history.result.tolist(), ["NR", "T", "L", "W"])
        s = stats(history, "A")
        self.assertEqual(
            (s["played"], s["wins"], s["ties"], s["no_results"], s["win_rate"]), (4, 1, 1, 1, 0.5)
        )
        self.assertEqual((s["highest_target"], s["highest_score"]), (151, 155))
        self.assertEqual(stats(team_history(matches, "B"), "B")["lowest_defended"], 169)
        self.assertEqual(breakdown(history, "opponent").iloc[0]["decided"], 2)


class Models(unittest.TestCase):
    def test_temporal_partitions(self):
        data = pd.DataFrame(
            [
                dict(date=f"{year}-01-01", match_id=year * 2 + i, label=i, event_id=0)
                for year in (2019, 2020, 2022, 2024, 2026, 2027)
                for i in (0, 1)
            ]
        )
        parts = partitions(data)
        self.assertEqual(sum(len(f) for f in parts.values()), 10)
        for left, right in zip(list(parts.values()), list(parts.values())[1:]):
            self.assertLess(left.date.max(), right.date.min())
        data.loc[2, "match_id"] = data.loc[0, "match_id"]
        with self.assertRaisesRegex(ValueError, "overlapping"):
            partitions(data)

    def test_class_order_terminals_and_match_weights(self):
        class Reversed:
            classes_ = np.array([1, 0])

            def predict_proba(self, X):
                return np.tile([0.8, 0.2], (len(X), 1))

        self.assertEqual(
            predict(ChaseState(20, 0, 0, 0, 0, 0), "B", "A", "V", Reversed())["chasing"], 0.8
        )
        self.assertEqual(
            predict(ChaseState(20, 19, 10, 119, 0, 0), "B", "A", "V", None), {"result": "tied"}
        )
        self.assertEqual(
            predict(ChaseState(1, 2, 0, 0, 2, 0), "B", "A", "V", None), {"result": "won"}
        )
        self.assertEqual(
            predict(ChaseState(20, 10, 10, 80, 0, 0), "B", "A", "V", None), {"result": "lost"}
        )
        frame = pd.DataFrame({"match_id": [1, 1, 2], "label": [1, 1, 0]})
        self.assertAlmostEqual(scores(frame, np.array([0.0, 0.0, 0.0]))["brier"], 0.5)

    def test_independent_preprocessing_unseen_and_serialization(self):
        x = pd.DataFrame(
            [features(ChaseState(150, 0, 0, 0, 0, 0), "B", "A", v) for v in ("G1", "G2")]
        )
        m = estimator("logistic", {}, FULL).fit(x, [0, 1])
        self.assertIsNot(m["features"], estimator("forest", {"max_depth": 8}, FULL)["features"])
        x["venue"] = "new"
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            artifact = folder / "estimator.joblib"
            joblib.dump(m, artifact)
            report = dict(
                dataset="test",
                feature_version=FEATURE_VERSION,
                versions={},
                artifact_sha256=digest(artifact),
            )
            write_json(folder / "report.json", report)
            np.testing.assert_array_equal(
                probability(load_bundle(folder, "test"), x), probability(m, x)
            )
            with self.assertRaisesRegex(ValueError, "another dataset"):
                load_bundle(folder, "stale")
            write_json(folder / "report.json", {**report, "feature_version": "other"})
            with self.assertRaisesRegex(ValueError, "another dataset"):
                load_bundle(folder, "test")
            write_json(folder / "report.json", {**report, "versions": {"joblib": "0.0.0"}})
            with self.assertRaisesRegex(ValueError, "Install joblib==0.0.0"):
                load_bundle(folder, "test")
            write_json(folder / "report.json", report)
            artifact.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "checksum"):
                load_bundle(folder, "test")


class Dashboard(unittest.TestCase):
    def test_clean_checkout(self):
        with tempfile.TemporaryDirectory() as temp, patch("ipl.dashboard.ROOT", Path(temp)):
            app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=15).run()
            self.assertFalse(app.exception)
            self.assertIn("Prepare the match data", app.info[0].value)

    def test_prediction_rerun_terminal_unsupported_and_analytics(self):
        with tempfile.TemporaryDirectory() as temp, patch("ipl.dashboard.ROOT", Path(temp)):
            root = Path(temp)
            source = root / "source.zip"
            with ZipFile(source, "w") as archive:
                archive.writestr("1.json", json.dumps(fixture()))
            folder = build(source, root / "data")
            app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=15).run()
            self.assertFalse(app.exception)
            self.assertTrue(any("Train the probability" in n.value for n in app.info))
            bundle = root / "model/generations/fixture"
            bundle.mkdir(parents=True)
            x = pd.read_csv(folder / "states.csv")[FULL]
            model = estimator("constant", {}, CORE).fit(x, [0, 1])
            joblib.dump(model, bundle / "estimator.joblib")
            write_json(
                bundle / "report.json",
                dict(
                    dataset=json.loads((folder / "manifest.json").read_text())["dataset_id"],
                    feature_version=FEATURE_VERSION,
                    versions={},
                    artifact_sha256=digest(bundle / "estimator.joblib"),
                ),
            )
            write_json(root / "model/current.json", {"generation": "fixture"})
            app.run().button[0].click().run()
            self.assertFalse(app.exception)
            self.assertTrue(any("equal probability" in x.value for x in app.markdown))
            self.assertTrue(any("Active model: Logistic Regression" in c.value for c in app.caption))
            next(n for n in app.number_input if n.label == "Scoreboard runs").set_value(85).run()
            self.assertFalse(any("equal probability" in x.value for x in app.markdown))
            next(n for n in app.number_input if n.label == "Recent runs").set_value(99).run()
            self.assertTrue(any("Momentum exceeds scoreboard" in e.value for e in app.error))
            next(n for n in app.number_input if n.label == "Scoreboard runs").set_value(150).run()
            self.assertTrue(any("won the regulation" in x.value for x in app.success))
            app.selectbox[0].set_value("Super Over").run()
            self.assertTrue(any("outside" in n.value for n in app.info))
            app.sidebar.radio[0].set_value("Team & Venue Analytics").run()
            self.assertFalse(app.exception)
            self.assertTrue(any(n.label == "Highest target chased" for n in app.metric))
            self.assertTrue(any(n.label == "Mean target" for n in app.metric))
