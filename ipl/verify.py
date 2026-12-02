"""Independently reconcile both published tables, including every rolling window."""

import json

import numpy as np
import pandas as pd

from .data import ROOT, current


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def verify_tables(matches, states):
    require(matches.match_id.is_unique, "duplicate_match")
    ordinary = matches[matches.outcome.eq("decided") & matches.method.isna()]
    require(
        ordinary.chase_score.notna().all()
        and ordinary.target.notna().all()
        and ordinary.chase_score.ge(ordinary.target)
        .eq(ordinary.winner.eq(ordinary.batting_team))
        .all(),
        "historical_winner_mismatch",
    )
    ties = matches[matches.outcome.eq("tie") & matches.method.isna()]
    require(ties.chase_score.eq(ties.target - 1).all(), "historical_tie_mismatch")
    eligible = matches[matches.ml_status.eq("eligible")].set_index("match_id")
    require(set(states.match_id) == set(eligible.index), "eligible_match_coverage")
    require(not states.duplicated(["match_id", "event_id"]).any(), "duplicate_event")
    for key, rows in states.groupby("match_id", sort=False):
        match = eligible.loc[key]
        balls = rows.balls_completed.to_numpy()
        runs = rows.current_runs.to_numpy()
        wickets = rows.current_wickets.to_numpy()
        target = match.target
        require(np.array_equal(rows.event_id, np.arange(len(rows))), "noncontiguous_event")
        require((balls[0], runs[0], wickets[0]) == (0, 0, 0), "missing_start")
        require(np.isin(np.diff(balls), [0, 1]).all() and balls[-1] < 120, "ball_progression")
        require(np.all(np.diff(runs) >= 0) and runs[-1] < target, "score_progression")
        require(np.all(np.diff(wickets) >= 0) and wickets[-1] < 10, "wicket_progression")
        # The first occurrence of k completed balls is the end of legal ball k.
        first = np.searchsorted(balls, np.maximum(0, balls - 30), side="left")
        require(np.array_equal(rows.recent_runs, runs - runs[first]), "incorrect_recent_runs")
        require(
            np.array_equal(rows.recent_wickets, wickets - wickets[first]),
            "incorrect_recent_wickets",
        )
        require(
            np.array_equal(rows.balls_remaining, 120 - balls)
            and np.array_equal(rows.runs_required, target - runs)
            and np.array_equal(rows.wickets_remaining, 10 - wickets),
            "resource_identity",
        )
        expected_crr = np.divide(6 * runs, balls, out=np.full(len(rows), np.nan), where=balls > 0)
        require(
            np.allclose(rows.current_run_rate, expected_crr, equal_nan=True)
            and np.allclose(rows.required_run_rate, 6 * (target - runs) / (120 - balls)),
            "rate_mismatch",
        )
        require(
            target == match.first_total + 1 and (rows.target == target).all(), "target_mismatch"
        )
        won = match.chase_score >= target
        require(
            won == (match.winner == match.batting_team) and (rows.label == int(won)).all(),
            "label_mismatch",
        )
        for col in ("date", "season", "batting_team", "bowling_team", "venue"):
            require(rows[col].eq(match[col]).all(), "context_mismatch")
    return {
        "source_matches": len(matches),
        "eligible_matches": len(eligible),
        "verified_live_states": len(states),
        "score_checked_decisions": len(ordinary),
        "score_checked_ties": len(ties),
    }


def main():
    folder, _ = current(ROOT / "data")
    frames = [
        pd.read_csv(folder / name, dtype={"match_id": str, "season": str})
        for name in ("matches.csv", "states.csv")
    ]
    print(json.dumps(verify_tables(*frames), indent=2))


if __name__ == "__main__":
    main()
