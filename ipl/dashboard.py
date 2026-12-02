"""Streamlit views backed by match history and the shared chase-state contract."""

import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from .analytics import breakdown, rate, stats, team_history
from .cricket import ChaseState, DataError
from .data import ROOT, current, processor_hash
from .inference import load_bundle, predict


@st.cache_data
def load_matches(generation, _root, signature):
    folder, meta = current(_root)
    if folder.name != generation:
        raise ValueError("Dataset changed while loading. Rerun the dashboard.")
    return pd.read_csv(folder / "matches.csv", dtype={"season": str, "match_id": str}), meta[
        "dataset_id"
    ]


@st.cache_resource
def cached_model(folder, dataset_id, signature):
    return load_bundle(folder, dataset_id)


def percent(v):
    return "—" if pd.isna(v) else f"{v:.1%}"


def number(v):
    return "—" if pd.isna(v) else f"{v:.0f}"


def metrics(items):
    for col, (label, value) in zip(st.columns(len(items)), items):
        col.metric(label, value)


def display_history(rows):
    columns = [
        "date",
        "season",
        "team1",
        "team2",
        "venue",
        "first_total",
        "target",
        "chase_score",
        "winner",
        "outcome",
        "format_status",
        "target_overs",
        "method",
        "tiebreak_winner",
    ]
    st.dataframe(rows[columns], hide_index=True, width="stretch")


def gauge(team, p, color):
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=p * 100,
            title={"text": team},
            number={"suffix": "%", "valueformat": ".1f"},
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": color}},
        )
    )
    fig.update_layout(height=210, margin=dict(t=48, b=8, l=30, r=30))
    st.plotly_chart(fig, width="stretch")


def predictor(matches, dataset_id, team_color):
    st.header("Live win probability")
    st.caption(
        "Manual second-innings scoreboard · Standard 20-over IPL chase · Probabilities are conditional on a decisive regulation result."
    )
    scope = st.selectbox(
        "Innings conditions",
        [
            "Standard chase",
            "Revised target or allocation",
            "Super Over",
            "Penalty adjustment, unavailable batter or miscounted over",
        ],
    )
    if scope != "Standard chase":
        st.info("This innings is outside the predictor’s supported scope.")
        return
    left, right = st.columns(2)
    with left:
        st.subheader("Match context")
        seasons = sorted(matches.season.dropna().unique(), reverse=True)
        season = st.selectbox("Season", seasons)
        history = matches[matches.season == season]
        teams = sorted(set(history.team1.dropna()) | set(history.team2.dropna()))
        venue = st.selectbox("Venue", sorted(history.venue.dropna().unique()))
        bat = st.selectbox("Batting team", teams)
        bowl = st.selectbox("Bowling team", [t for t in teams if t != bat])
        target = st.number_input("Winning target", min_value=1, value=150)
    with right:
        st.subheader("Chase situation")
        over, ball = st.columns(2)
        overs = over.number_input("Completed overs", min_value=0, max_value=20, value=12)
        part = ball.number_input(
            "Legal balls in current over", min_value=0, max_value=5, value=0, disabled=overs == 20
        )
        balls = 6 * overs + (0 if overs == 20 else part)
        runs = st.number_input("Scoreboard runs", min_value=0, value=80)
        wickets = st.number_input("Wickets fallen", min_value=0, max_value=10, value=2)
        rr, rw = runs, wickets
        try:
            scoreboard = ChaseState(target, runs, wickets, balls, rr, rw)
        except DataError as exc:
            st.error(str(exc).replace("_", " ").capitalize())
            return
        if scoreboard.status == "live" and balls > 30:
            st.caption(
                "Recent totals include every run and dismissal since the end of legal ball "
                f"{balls - 30}. Include wides and no-balls since that boundary."
            )
            rr = st.number_input("Recent runs", min_value=0, value=28)
            rw = st.number_input("Recent wickets", min_value=0, max_value=10, value=1)
    try:
        state = ChaseState(target, runs, wickets, balls, rr, rw)
    except DataError as exc:
        st.error(str(exc).replace("_", " ").capitalize())
        return
    if state.status != "live":
        result = predict(state, bat, bowl, venue, None)["result"]
        st.success(
            {
                "won": f"{bat} won the regulation chase.",
                "lost": f"{bowl} defended the target.",
                "tied": "Regulation innings tied.",
            }[result]
        )
        return
    metrics(
        [
            ("Runs required", target - runs),
            ("Balls remaining", 120 - balls),
            ("Required rate", f"{state.required_rate:.2f}"),
            ("Wickets remaining", 10 - wickets),
        ]
    )
    model_root = ROOT / "model"
    try:
        generation = json.loads((model_root / "current.json").read_text())["generation"]
        folder = model_root / "generations" / generation
        signature = tuple(
            (p.stat().st_mtime_ns, p.stat().st_size)
            for p in [folder / "report.json", folder / "estimator.joblib"]
        )
    except (OSError, KeyError, ValueError, TypeError):
        st.info("Train the probability model with python -m ipl.train.")
        return
    key = (dataset_id, generation, signature, season, venue, bat, bowl, state)
    if st.button("Predict win probability"):
        try:
            model = cached_model(folder, dataset_id, signature)
            result = predict(state, bat, bowl, venue, model)
        except (OSError, KeyError, ValueError) as exc:
            st.error(str(exc))
            return
        st.session_state.last_prediction = (key, result)
        history = st.session_state.get("predictions", [])
        st.session_state.predictions = (
            [
                (
                    generation,
                    {
                        "Match": f"{bat} vs {bowl}",
                        "Score": f"{runs}/{wickets}",
                        "Overs": f"{balls // 6}.{balls % 6}",
                        "Chase probability": percent(result["chasing"]),
                    },
                )
            ]
            + history
        )[:5]
    previous = st.session_state.get("last_prediction")
    if previous and previous[0] == key:
        result = previous[1]
        for col, team, p in zip(
            st.columns(2), (bat, bowl), (result["chasing"], result["defending"])
        ):
            with col:
                gauge(team, p, team_color(team)["primary"])
        st.write(
            "Both sides have equal probability."
            if result["chasing"] == result["defending"]
            else f"{bat if result['chasing'] > 0.5 else bowl} has the higher estimated probability."
        )
        st.caption(
            "Active model: Logistic Regression using 7 match-state & momentum features. "
            "Team and venue selections label the matchup and filter history without changing the forecast."
        )
    history = [row for gen, row in st.session_state.get("predictions", []) if gen == generation]
    if history:
        with st.expander("Recent manual predictions"):
            st.dataframe(history, hide_index=True)
    with st.expander("Head-to-head history"):
        records = team_history(matches, bat)
        records = records[records.opponent == bowl]
        if st.checkbox("Selected season only"):
            records = records[records.season == season]
        st.caption("Descriptive history through the end of the dataset.")
        display_history(records)


def analytics(matches, team_color):
    st.header("Team & venue analytics")
    st.caption(
        "Every match in the source archive. Win rates use decided regulation outcomes, including revised-target decisions. Ties retain their separate tiebreak winner. Compare groups using their match counts."
    )
    teams, venues = st.tabs(["Team analytics", "Venue analytics"])
    with teams:
        team = st.selectbox(
            "Select team", sorted(set(matches.team1.dropna()) | set(matches.team2.dropna()))
        )
        rows = team_history(matches, team)
        s = stats(rows, team)
        metrics(
            [
                ("Played", s["played"]),
                ("Wins", s["wins"]),
                ("Losses", s["losses"]),
                ("Win rate", percent(s["win_rate"])),
            ]
        )
        metrics(
            [
                ("Ties", s["ties"]),
                ("No results", s["no_results"]),
                ("Chase success", percent(s["chase"])),
                ("Defend success", percent(s["defend"])),
            ]
        )
        st.caption(f"Decided chases: {s['chases']} · Decided defences: {s['defends']}")
        metrics(
            [
                ("Highest target chased", number(s["highest_target"])),
                ("Highest winning chase score", number(s["highest_score"])),
                ("Lowest defended · all formats", number(s["lowest_defended"])),
                ("Lowest defended · 20 overs", number(s["lowest_full_length"])),
            ]
        )
        st.caption(
            f"Mean recorded first innings when batting first: {number(s['average_first'])} runs."
        )
        st.write("Last five · newest first", " ".join(rows.result.head(5)))
        st.write("Last ten · newest first", " ".join(rows.result.head(10)))
        st.subheader("Season win rate")
        st.bar_chart(
            breakdown(rows, "season"), x="season", y="win %", color=team_color(team)["primary"]
        )
        for group in ["opponent", "venue"]:
            with st.expander(f"Record by {group}"):
                st.dataframe(
                    breakdown(rows, group).sort_values("win %", ascending=False), hide_index=True
                )
        st.subheader("Match history")
        selected = st.selectbox("History season", ["All seasons", *rows.season.dropna().unique()])
        display_history(rows if selected == "All seasons" else rows[rows.season == selected])
    with venues:
        venue = st.selectbox("Select venue", sorted(matches.venue.dropna().unique()))
        rows = matches[matches.venue == venue].sort_values(["date", "match_id"], ascending=False)
        wins = rows.chase_result.eq("chased")
        decided = rows.chase_result.isin(["chased", "defended"])
        metrics(
            [
                ("Matches", len(rows)),
                ("Mean target", number(rows.target.mean())),
                ("Chase success", percent(rate(wins.sum(), decided.sum()))),
                ("Matches per season", f"{len(rows) / rows.season.nunique():.1f}"),
            ]
        )
        season = (
            rows.assign(chased=wins, decided=decided).groupby("season")[["chased", "decided"]].sum()
        )
        season["Chase win %"] = 100 * season.chased / season.decided.replace(0, float("nan"))
        st.bar_chart(season["Chase win %"])
        display_history(rows)


def render(team_color):
    root = ROOT / "data"
    try:
        generation = json.loads((root / "processed/current.json").read_text())["generation"]
        folder = root / "processed" / generation
        signature = (
            processor_hash(),
            *[
                (p.stat().st_mtime_ns, p.stat().st_size)
                for p in (
                    folder / "matches.csv",
                    folder / "states.csv",
                    folder / "quality.json",
                    folder / "manifest.json",
                )
            ],
        )
        matches, dataset_id = load_matches(generation, root, signature)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        st.info(
            "Prepare the match data with python -m ipl.data download and python -m ipl.data build."
        )
        st.caption(str(exc))
        return
    st.sidebar.header("🏏 IPL Predictor")
    page = st.sidebar.radio("Pages", ["Live Predictor", "Team & Venue Analytics"])
    st.sidebar.caption(f"{len(matches):,} source matches · {matches.season.nunique()} seasons")
    if page == "Live Predictor":
        predictor(matches, dataset_id, team_color)
    else:
        analytics(matches, team_color)
