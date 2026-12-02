"""Reconstruct regulation innings and keep match history independent of ML eligibility."""

from datetime import date

from .cricket import BALLS, DataError, Scorebook, count, features, read_event, scoreboard_runs
from .names import GROUNDS, TEAMS, VENUES, canonical


def innings_total(innings):
    overs = innings["overs"]
    if not overs:
        return None
    penalties = innings.get("penalty_runs", {})
    if set(penalties) - {"pre", "post"}:
        raise DataError("unknown_penalty")
    return sum(scoreboard_runs(d) for over in overs for d in over["deliveries"]) + sum(
        count(n, "invalid_penalty") for n in penalties.values()
    )


def events(innings, version):
    overs = innings["overs"]
    if not 1 <= len(overs) <= 20:
        raise DataError("invalid_over_count")
    dismissed = set()
    for index, over in enumerate(overs):
        if count(over["over"], "invalid_over_sequence") != index or not over["deliveries"]:
            raise DataError("invalid_over_sequence")
        balls = 0
        for delivery in over["deliveries"]:
            if balls >= 6:
                raise DataError("over_length")
            expected = f"{index}.{balls + 1}"
            if ("actual_delivery" in delivery or version in {"1.2.0", "1.3.0"}) and delivery.get(
                "actual_delivery"
            ) != expected:
                raise DataError("delivery_sequence")
            event = read_event(delivery)
            if any(w["kind"] == "retired hurt" for w in delivery.get("wickets", [])):
                raise DataError("retired_hurt_availability")
            for wicket in delivery.get("wickets", []):
                batter = wicket["player_out"]
                if not isinstance(batter, str) or not batter.strip() or batter in dismissed:
                    raise DataError("invalid_dismissed_batter")
                dismissed.add(batter)
            balls += int(event.legal)
            yield event
        if index < len(overs) - 1 and balls != 6:
            raise DataError("over_length")


def live_rows(match, record):
    info, innings = match["info"], match.get("innings", [])
    outcome = info["outcome"]
    if (
        info["event"]["name"] != "Indian Premier League"
        or info["match_type"] != "T20"
        or info["gender"] != "male"
        or info["team_type"] != "club"
    ):
        raise DataError("unsupported_competition")
    version = match["meta"]["data_version"]
    if version not in {"1.0.0", "1.1.0", "1.2.0", "1.3.0"}:
        raise DataError("unsupported_json_version")
    if record["outcome"] == "no result":
        raise DataError("no_result")
    if (
        any(i.get("super_over") for i in innings)
        or "eliminator" in outcome
        or "bowl_out" in outcome
    ):
        raise DataError("tiebreak")
    if "method" in outcome:
        raise DataError("special_method")
    if outcome.get("result"):
        raise DataError("regulation_tie" if outcome["result"] == "tie" else "special_result")
    if len(innings) != 2:
        raise DataError("innings_count")
    if info["overs"] != 20 or info["balls_per_over"] != 6:
        raise DataError("unsupported_allocation")
    for i in innings:
        for field in ("miscounted_overs", "absent_hurt", "penalty_runs", "declared", "forfeited"):
            if i.get(field):
                raise DataError(field)
    first, second = innings
    teams = {record["team1"], record["team2"]}
    bat, bowl = record["batting_team"], record["bowling_team"]
    if len(teams) != 2 or len(info["teams"]) != 2 or "" in teams or {bat, bowl} != teams:
        raise DataError("invalid_teams")
    if record["winner"] not in teams:
        raise DataError("invalid_winner")
    if not record["season"] or not record["venue"]:
        raise DataError("missing_context")
    try:
        date.fromisoformat(record["date"])
    except (TypeError, ValueError) as exc:
        raise DataError("invalid_date") from exc
    if record["first_total"] is None:
        raise DataError("missing_first_total")
    target = record["target"]
    count(target, "invalid_target")
    if "target" in second and second["target"]["overs"] != 20:
        raise DataError("revised_overs")
    if target != record["first_total"] + 1:
        raise DataError("target_mismatch")

    balls = wickets = 0
    for event in events(first, version):
        if wickets >= 10:
            raise DataError("events_after_completion")
        balls += event.legal
        wickets += event.wickets
    if wickets > 10 or (balls != BALLS and wickets != 10):
        raise DataError("incomplete_first_innings")

    book = Scorebook(target)
    rows = []
    label = int(record["winner"] == bat)
    state = book.snapshot()
    for event_id, event in enumerate(events(second, version)):
        following = book.record(event)
        rows.append(
            {
                "match_id": record["match_id"],
                "date": record["date"],
                "season": record["season"],
                "event_id": event_id,
                **features(state, bat, bowl, record["venue"]),
                "label": label,
            }
        )
        state = following
    if state.status not in {"won", "lost"}:
        raise DataError("incomplete_chase" if state.status == "live" else "unreported_tie")
    if state.runs != record["chase_score"] or (state.status == "won") != bool(label):
        raise DataError("result_mismatch")
    expected_margin = (
        {"wickets": 10 - state.wickets} if label else {"runs": target - 1 - state.runs}
    )
    if outcome.get("by") != expected_margin:
        raise DataError("margin_mismatch")
    return rows


def parse_match(match_id, match):
    record = dict.fromkeys(
        (
            "date",
            "season",
            "team1",
            "team2",
            "raw_team1",
            "raw_team2",
            "raw_venue",
            "venue",
            "venue_id",
            "batting_team",
            "bowling_team",
            "winner",
            "tiebreak_winner",
            "method",
            "scheduled_overs",
            "balls_per_over",
            "target_overs",
            "format_status",
            "first_total",
            "target",
            "target_source",
            "chase_score",
        )
    )
    record.update(match_id=match_id, outcome="unknown", chase_result=None, ml_status="eligible")
    try:
        info = match["info"]
        innings = match.get("innings", [])
        record["date"] = (info.get("dates") or [None])[0]
        record["season"] = str(info.get("season") or "")
        record["raw_venue"] = info.get("venue")
        record["venue"] = canonical(record["raw_venue"], VENUES)
        venue_id = info.get("registry", {}).get("venues", {}).get(record["raw_venue"])
        record["venue_id"] = venue_id
        if venue_id:
            record["venue"] = GROUNDS.get(venue_id, {}).get("name", record["raw_venue"])
        for index, team in enumerate(info.get("teams", [])[:2], 1):
            record[f"raw_team{index}"] = team
            record[f"team{index}"] = canonical(team, TEAMS)
        out = info["outcome"]
        record["scheduled_overs"] = info.get("overs")
        record["balls_per_over"] = info.get("balls_per_over")
        record["method"] = out.get("method")
        record["winner"] = canonical(out.get("winner"), TEAMS) or None
        record["tiebreak_winner"] = (
            canonical(out.get("eliminator") or out.get("bowl_out"), TEAMS) or None
        )
        record["outcome"] = out.get("result") or ("decided" if record["winner"] else "unknown")
        regulation = [i for i in innings if not i.get("super_over")]
        if regulation:
            record["bowling_team"] = canonical(regulation[0]["team"], TEAMS)
            record["first_total"] = innings_total(regulation[0])
        if len(regulation) >= 2:
            second = regulation[1]
            record["batting_team"] = canonical(second["team"], TEAMS)
            record["chase_score"] = innings_total(second)
            if "target" in second:
                record["target"] = second["target"]["runs"]
                record["target_overs"] = second["target"].get("overs")
                record["target_source"] = "official"
            elif (
                record["first_total"] is not None
                and not record["method"]
                and info.get("overs") == 20
            ):
                record["target"] = record["first_total"] + 1
                record["target_source"] = "reconstructed"
        if len(regulation) != len(innings) or record["tiebreak_winner"]:
            record["format_status"] = "tiebreak"
        elif record["method"]:
            record["format_status"] = "special_method"
        elif record["outcome"] == "no result":
            record["format_status"] = "no_result"
        elif record["scheduled_overs"] != 20 or record["target_overs"] not in (None, 20):
            record["format_status"] = "revised_allocation"
        elif len(regulation) == 2 and record["balls_per_over"] == 6:
            record["format_status"] = "regulation"
        else:
            record["format_status"] = "other"
        if record["outcome"] == "decided" and record["winner"] in (
            record["batting_team"],
            record["bowling_team"],
        ):
            record["chase_result"] = (
                "chased" if record["winner"] == record["batting_team"] else "defended"
            )
        return record, live_rows(match, record)
    except DataError as exc:
        record["ml_status"] = str(exc)
    except (KeyError, TypeError, IndexError, AttributeError):
        record["ml_status"] = "missing_or_malformed_field"
    return record, []
