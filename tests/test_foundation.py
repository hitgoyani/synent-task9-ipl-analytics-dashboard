import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from ipl.cricket import ChaseState, DataError, Event, Scorebook, features, read_event
from ipl.data import build, current, members
from ipl.names import TEAMS, VENUES, canonical
from ipl.parser import parse_match


def delivery(runs=0, extra=None, kinds=()):
    extras = extra or {}
    return {
        "runs": {
            "batter": runs,
            "extras": sum(extras.values()),
            "total": runs + sum(extras.values()),
        },
        "extras": extras,
        "wickets": [{"kind": k, "player_out": "Batter"} for k in kinds],
    }


def overs(balls):
    return [{"over": i // 6, "deliveries": balls[i : i + 6]} for i in range(0, len(balls), 6)]


def fixture():
    return {
        "meta": {"data_version": "1.1.0"},
        "info": {
            "event": {"name": "Indian Premier League"},
            "match_type": "T20",
            "gender": "male",
            "team_type": "club",
            "teams": ["A", "B"],
            "season": 2024,
            "dates": ["2024-03-25"],
            "venue": "Ground",
            "overs": 20,
            "balls_per_over": 6,
            "outcome": {"winner": "B", "by": {"wickets": 9}},
        },
        "innings": [
            {"team": "A", "overs": overs([delivery(1)] + [delivery()] * 119)},
            {
                "team": "B",
                "target": {"runs": 2, "overs": 20},
                "overs": [
                    {
                        "over": 0,
                        "deliveries": [
                            delivery(extra={"wides": 1}, kinds=["run out"]),
                            delivery(extra={"noballs": 1}),
                        ],
                    }
                ],
            },
        ],
    }


class Rules(unittest.TestCase):
    def test_illegal_runs_and_dismissals(self):
        for d, expected in [
            (delivery(4, {"noballs": 1}), Event(5, 0, False)),
            (delivery(extra={"wides": 2}, kinds=["stumped"]), Event(2, 1, False)),
            (delivery(extra={"noballs": 1}, kinds=["run out"]), Event(1, 1, False)),
            (delivery(extra={"byes": 2}), Event(2, 0, True)),
            (delivery(kinds=["retired hurt", "bowled"]), Event(0, 1, True)),
            (delivery(kinds=["retired out"]), Event(0, 1, True)),
        ]:
            self.assertEqual(read_event(d), expected)
        for d in [
            delivery(extra={"noballs": 1}, kinds=["caught"]),
            delivery(kinds=["unknown"]),
            delivery(extra={"noballs": 1, "wides": 1}),
            delivery(extra={"penalty": 5}),
        ]:
            with self.assertRaises(DataError):
                read_event(d)

    def test_momentum_boundary_and_pending_illegals(self):
        book = Scorebook(400)
        book.record(Event(2, 1, False))
        book.record(Event(4, 0, True))
        for _ in range(29):
            state = book.record(Event(1, 0, True))
        self.assertEqual((state.recent_runs, state.recent_wickets), (35, 1))
        state = book.record(Event(1, 1, False))
        self.assertEqual((state.balls, state.recent_runs, state.recent_wickets), (30, 36, 2))
        state = book.record(Event(0, 0, True))
        self.assertEqual((state.recent_runs, state.recent_wickets), (30, 1))

    def test_result_precedence_and_rate(self):
        for runs, wk, balls, status in [
            (100, 4, 119, "won"),
            (105, 5, 120, "won"),
            (99, 8, 120, "tied"),
            (99, 10, 92, "tied"),
            (98, 10, 92, "lost"),
            (98, 8, 120, "lost"),
            (99, 9, 119, "live"),
        ]:
            s = ChaseState(100, runs, wk, balls, 0, 0)
            self.assertEqual(s.status, status)
            if balls == 120:
                self.assertIsNone(s.required_rate)
            if status != "live":
                with self.assertRaisesRegex(DataError, "terminal"):
                    features(s, "A", "B", "V")

    def test_input_validation(self):
        for args in [
            (0, 0, 0, 0, 0, 0),
            (1, -1, 0, 0, 0, 0),
            (1, 0, 1, 0, 0, 1),
            (2, 1, 0, 0, 0, 0),
            (10, 1, 0, 30, 0, 0),
            (10, 1, 0, 31, 2, 0),
            (10, 0, 11, 40, 0, 1),
            (10, 0, 0, 121, 0, 0),
        ]:
            with self.assertRaises(DataError):
                ChaseState(*args)
        with self.assertRaises(DataError):
            features(ChaseState(1, 0, 0, 0, 0, 0), "A", "A", "V")

    def test_aliases(self):
        self.assertEqual(canonical("Delhi Daredevils", TEAMS), "Delhi Capitals")
        self.assertNotEqual(
            canonical("Deccan Chargers", TEAMS), canonical("Sunrisers Hyderabad", TEAMS)
        )
        self.assertNotEqual(
            canonical("Maharaja Yadavindra Singh International Cricket Stadium, Mullanpur", VENUES),
            canonical("Punjab Cricket Association IS Bindra Stadium", VENUES),
        )


class Parser(unittest.TestCase):
    def test_start_illegal_finish_and_manual_feature_parity(self):
        rec, rows = parse_match("1", fixture())
        self.assertEqual((rec["ml_status"], rec["target"], rec["chase_score"]), ("eligible", 2, 2))
        self.assertEqual([r["event_id"] for r in rows], [0, 1])
        for r, runs, wk in zip(rows, [0, 1], [0, 1]):
            manual = features(ChaseState(2, runs, wk, 0, runs, wk), "B", "A", "Ground")
            self.assertEqual(manual, {k: r[k] for k in manual})
            self.assertIsNone(r["current_run_rate"])

    def test_whole_match_exclusions(self):
        for path, value, reason in [
            (("innings", 1, "super_over"), True, "tiebreak"),
            (("info", "outcome", "method"), "DLS", "special_method"),
            (("info", "outcome", "eliminator"), "B", "tiebreak"),
            (("info", "outcome", "result"), "tie", "regulation_tie"),
            (("info", "outcome", "result"), "no result", "no_result"),
            (("info", "overs"), 19, "unsupported_allocation"),
            (("info", "balls_per_over"), 8, "unsupported_allocation"),
            (("innings", 1, "target", "overs"), 19.2, "revised_overs"),
            (("innings", 1, "target", "runs"), 3, "target_mismatch"),
            (("innings", 0, "penalty_runs"), {"pre": 5}, "penalty_runs"),
            (("innings", 0, "absent_hurt"), ["A"], "absent_hurt"),
            (("innings", 1, "miscounted_overs"), {"0": {"balls": 5}}, "miscounted_overs"),
            (("innings", 1, "overs", 0, "over"), 1, "invalid_over_sequence"),
            (("info", "outcome", "winner"), "A", "result_mismatch"),
            (("info", "outcome", "by"), {"wickets": 8}, "margin_mismatch"),
            (
                ("innings", 1, "overs", 0, "deliveries", 0, "actual_delivery"),
                "0.2",
                "delivery_sequence",
            ),
            (
                ("innings", 0, "overs", 0, "deliveries", 0, "wickets"),
                [{"kind": "retired hurt"}],
                "retired_hurt_availability",
            ),
            (("innings", 0, "overs", 0, "deliveries", 0, "runs", "total"), -1, "invalid_runs"),
            (("info", "teams"), ["A", "A"], "invalid_teams"),
        ]:
            with self.subTest(reason=reason):
                m = fixture()
                obj = m
                for k in path[:-1]:
                    obj = obj[k]
                obj[path[-1]] = value
                rec, rows = parse_match("1", m)
                self.assertEqual((rec["ml_status"], rows), (reason, []))

    def test_missing_fields_and_incomplete_innings(self):
        for index, reason in [(0, "incomplete_first_innings"), (1, "incomplete_chase")]:
            m = fixture()
            m["innings"][index]["overs"].pop()
            if index == 1:
                m["innings"][1]["overs"] = overs([delivery()])
            self.assertEqual(parse_match("1", m)[0]["ml_status"], reason)
        m = fixture()
        del m["innings"][1]["target"]
        self.assertEqual(parse_match("1", m)[0]["target_source"], "reconstructed")
        del m["info"]["balls_per_over"]
        self.assertEqual(parse_match("1", m)[0]["ml_status"], "missing_or_malformed_field")

    def test_no_partial_rows_after_completion(self):
        m = fixture()
        m["innings"][1]["overs"][0]["deliveries"].append(delivery())
        rec, rows = parse_match("1", m)
        self.assertEqual((rec["ml_status"], rows), ("events_after_completion", []))

    def test_tenth_wicket_ends_chase_early(self):
        match = fixture()
        match["info"]["outcome"] = {"winner": "A", "by": {"runs": 1}}
        balls = [delivery(kinds=["bowled"]) for _ in range(10)]
        for i, d in enumerate(balls):
            d["wickets"][0]["player_out"] = f"Batter {i}"
        match["innings"][1]["overs"] = overs(balls)
        rec, rows = parse_match("1", match)
        self.assertEqual(
            (rec["ml_status"], len(rows), rows[-1]["current_wickets"]), ("eligible", 10, 9)
        )
        balls[-1]["wickets"][0]["player_out"] = "Batter 0"
        self.assertEqual(parse_match("1", match)[0]["ml_status"], "invalid_dismissed_batter")

    def test_real_archive(self):
        archive = Path(__file__).with_name("fixtures") / "cricsheet_sample.zip"
        with ZipFile(archive) as z:
            for match_id, outcome in [
                ("1082591", "eligible"),
                ("829741", "tiebreak"),
                ("829803", "revised_overs"),
            ]:
                rec, rows = parse_match(match_id, json.loads(z.read(match_id + ".json")))
                self.assertEqual(rec["ml_status"], outcome)
                if rows:
                    self.assertEqual(
                        (rec["first_total"], rec["target"], rec["chase_score"]), (207, 208, 172)
                    )
                    self.assertTrue(all(r["label"] == 0 and r["balls_remaining"] > 0 for r in rows))
            rec, rows = parse_match("1426280", json.loads(z.read("1426280.json")))
            self.assertEqual(
                (rec["first_total"], rec["target"], rec["chase_score"], rec["winner"]),
                (261, 262, 262, "Punjab Kings"),
            )
            self.assertTrue(rows)


class Dataset(unittest.TestCase):
    def test_cache_integrity_force_and_source_change(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            zpath = root / "ipl.zip"
            with ZipFile(zpath, "w") as z:
                z.writestr("1.json", json.dumps(fixture()))
            first = build(zpath, root)
            self.assertEqual(first, build(zpath, root))
            meta = current(root)[1]
            second = build(zpath, root, force=True)
            self.assertEqual(meta, current(root)[1])
            (second / "states.csv").write_text("corrupt")
            self.assertNotEqual(build(zpath, root), second)
            with self.assertRaisesRegex(ValueError, "checksum"):
                build(zpath, root, expected_sha="bad")
            with patch("ipl.data.processor_hash", return_value="changed"):
                self.assertNotEqual(build(zpath, root), first)
            with ZipFile(zpath, "w") as z:
                m = fixture()
                m["info"]["outcome"] = {"result": "no result"}
                z.writestr("1.json", json.dumps(m))
            out = build(zpath, root)
            q = json.loads((out / "quality.json").read_text())
            self.assertEqual((q["matches"], q["live_states"]), (1, 0))
            with (out / "matches.csv").open() as f:
                self.assertEqual(next(csv.DictReader(f))["outcome"], "no result")

    def test_duplicate_and_unsafe_archive(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "ipl.zip"
            with ZipFile(path, "w") as z:
                z.writestr("../1.json", "{}")
                with self.assertRaisesRegex(ValueError, "unexpected_archive_member"):
                    members(z)
            with ZipFile(path, "w") as z:
                for n in ("1.json", "2.json"):
                    z.writestr(n, json.dumps(fixture()))
            with self.assertRaisesRegex(ValueError, "duplicate_match"):
                build(path, root)
            self.assertFalse((root / "processed/current.json").exists())
