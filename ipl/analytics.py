"""Descriptive statistics over one row per recorded match."""

import pandas as pd


def team_history(matches, team):
    rows = matches.loc[(matches.team1 == team) | (matches.team2 == team)].copy()
    rows["opponent"] = rows.team1.where(rows.team1 != team, rows.team2)
    rows["result"] = rows.outcome.replace({"tie": "T", "no result": "NR", "unknown": "?"})
    decided = rows.outcome.eq("decided") & (rows.winner.eq(rows.team1) | rows.winner.eq(rows.team2))
    rows.loc[rows.outcome.eq("decided") & ~decided, "result"] = "?"
    rows.loc[decided, "result"] = "L"
    rows.loc[decided & rows.winner.eq(team), "result"] = "W"
    return rows.sort_values(["date", "match_id"], ascending=False)


def stats(history, team):
    won, lost = history.result.eq("W"), history.result.eq("L")
    chasing = history.batting_team.eq(team) & (won | lost)
    defending = history.bowling_team.eq(team) & (won | lost)
    return dict(
        played=len(history),
        wins=int(won.sum()),
        losses=int(lost.sum()),
        ties=int(history.result.eq("T").sum()),
        no_results=int(history.result.eq("NR").sum()),
        win_rate=rate(won.sum(), (won | lost).sum()),
        chase=rate((chasing & won).sum(), chasing.sum()),
        defend=rate((defending & won).sum(), defending.sum()),
        chases=int(chasing.sum()),
        defends=int(defending.sum()),
        highest_target=history.loc[chasing & won, "target"].max(),
        highest_score=history.loc[chasing & won, "chase_score"].max(),
        lowest_defended=history.loc[defending & won, "first_total"].min(),
        lowest_full_length=history.loc[
            defending & won & history.format_status.eq("regulation"), "first_total"
        ].min(),
        average_first=history.loc[history.bowling_team.eq(team), "first_total"].mean(),
    )


def rate(wins, decided):
    return float(wins / decided) if decided else None


def breakdown(history, column):
    result = []
    for key, rows in history.groupby(column):
        wins = rows.result.eq("W").sum()
        decided = rows.result.isin(["W", "L"]).sum()
        fraction = rate(wins, decided)
        result.append(
            {
                column: key,
                "matches": len(rows),
                "decided": int(decided),
                "wins": int(wins),
                "win %": round(100 * fraction, 1) if fraction is not None else None,
            }
        )
    return pd.DataFrame(result)
