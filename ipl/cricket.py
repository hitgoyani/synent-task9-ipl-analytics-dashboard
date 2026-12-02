"""A scoreboard snapshot immediately before the next delivery event."""

from collections import deque
from dataclasses import dataclass

BALLS = 120
WINDOW = 30
FEATURE_VERSION = "event-window-1"


class DataError(ValueError):
    """Stable reason code for an unsupported or inconsistent source record."""


def count(value, reason):
    if type(value) is not int or value < 0:
        raise DataError(reason)
    return value


@dataclass(frozen=True)
class Event:
    runs: int
    wickets: int
    legal: bool

    def __post_init__(self):
        count(self.runs, "invalid_runs")
        count(self.wickets, "invalid_wickets")
        if type(self.legal) is not bool:
            raise DataError("invalid_delivery_legality")


DISMISSALS = {
    "bowled",
    "caught",
    "caught and bowled",
    "lbw",
    "stumped",
    "run out",
    "retired out",
    "hit wicket",
    "obstructing the field",
    "hit the ball twice",
    "handled the ball",
    "timed out",
}
NO_BALL_OUT = {"run out", "obstructing the field", "hit the ball twice", "handled the ball"}
WIDE_OUT = {"run out", "obstructing the field", "stumped", "hit wicket"}


def scoreboard_runs(delivery):
    runs = delivery["runs"]
    total = count(runs["total"], "invalid_runs")
    if total != count(runs["batter"], "invalid_runs") + count(runs["extras"], "invalid_runs"):
        raise DataError("inconsistent_runs")
    extras = delivery.get("extras", {})
    if set(extras) - {"byes", "legbyes", "wides", "noballs", "penalty"}:
        raise DataError("unknown_extras")
    if (
        any(count(n, "invalid_extras") == 0 for n in extras.values())
        or sum(extras.values()) != runs["extras"]
    ):
        raise DataError("inconsistent_extras")
    if "wides" in extras and (
        "noballs" in extras or runs["batter"] or "byes" in extras or "legbyes" in extras
    ):
        raise DataError("inconsistent_extras")
    return total


def read_event(delivery):
    runs = scoreboard_runs(delivery)
    extras = delivery.get("extras", {})
    if "penalty" in extras:
        raise DataError("penalty_runs")
    wickets = 0
    for item in delivery.get("wickets", []):
        kind = item["kind"]
        if kind == "retired hurt":
            continue
        if kind not in DISMISSALS:
            raise DataError("unknown_dismissal")
        # Retirements can be attached to the preceding delivery.
        if kind != "retired out" and (
            ("noballs" in extras and kind not in NO_BALL_OUT)
            or ("wides" in extras and kind not in WIDE_OUT)
        ):
            raise DataError("invalid_illegal_ball_dismissal")
        wickets += 1
    return Event(runs, wickets, "wides" not in extras and "noballs" not in extras)


@dataclass(frozen=True)
class ChaseState:
    target: int
    runs: int
    wickets: int
    balls: int
    recent_runs: int
    recent_wickets: int

    def __post_init__(self):
        for value in (
            self.target,
            self.runs,
            self.wickets,
            self.balls,
            self.recent_runs,
            self.recent_wickets,
        ):
            count(value, "negative_or_noninteger_state")
        if self.target < 1 or self.wickets > 10 or self.balls > BALLS:
            raise DataError("invalid_target_wickets_or_balls")
        if self.wickets == 10 and self.runs >= self.target:
            raise DataError("target_reached_with_ten_wickets")
        if self.recent_runs > self.runs or self.recent_wickets > self.wickets:
            raise DataError("momentum_exceeds_scoreboard")
        if self.balls <= WINDOW and (self.runs, self.wickets) != (
            self.recent_runs,
            self.recent_wickets,
        ):
            raise DataError("first_30_balls_must_include_entire_score")
        if self.balls == 0 and self.wickets > self.runs:
            raise DataError("unreachable_before_first_legal_ball")

    @property
    def status(self):
        if self.runs >= self.target:
            return "won"
        if self.wickets == 10 or self.balls == BALLS:
            return "tied" if self.runs == self.target - 1 else "lost"
        return "live"

    @property
    def required_rate(self):
        if self.balls == BALLS:
            return None
        return 6 * max(0, self.target - self.runs) / (BALLS - self.balls)


class Scorebook:
    """Store cumulative scores at the most recent 31 legal-ball boundaries."""

    def __init__(self, target):
        self.target = target
        self.runs = self.wickets = self.balls = 0
        self.boundaries = deque([(0, 0)], maxlen=WINDOW + 1)

    def snapshot(self):
        previous_runs, previous_wickets = self.boundaries[0]
        return ChaseState(
            self.target,
            self.runs,
            self.wickets,
            self.balls,
            self.runs - previous_runs,
            self.wickets - previous_wickets,
        )

    def record(self, event):
        if self.snapshot().status != "live":
            raise DataError("events_after_completion")
        self.runs += event.runs
        self.wickets += event.wickets
        if event.legal:
            self.balls += 1
            self.boundaries.append((self.runs, self.wickets))
        return self.snapshot()


CONTEXT = ("batting_team", "bowling_team", "venue")
NUMERIC = (
    "target",
    "current_runs",
    "current_wickets",
    "wickets_remaining",
    "balls_completed",
    "balls_remaining",
    "runs_required",
    "current_run_rate",
    "required_run_rate",
    "recent_runs",
    "recent_wickets",
)


def features(state: ChaseState, batting_team: str, bowling_team: str, venue: str) -> dict:
    if state.status != "live":
        raise DataError("terminal_state")
    if not all(isinstance(x, str) and x.strip() for x in (batting_team, bowling_team, venue)):
        raise DataError("missing_context")
    if batting_team == bowling_team:
        raise DataError("identical_teams")
    return {
        "batting_team": batting_team,
        "bowling_team": bowling_team,
        "venue": venue,
        "target": state.target,
        "current_runs": state.runs,
        "current_wickets": state.wickets,
        "wickets_remaining": 10 - state.wickets,
        "balls_completed": state.balls,
        "balls_remaining": BALLS - state.balls,
        "runs_required": state.target - state.runs,
        "current_run_rate": 6 * state.runs / state.balls if state.balls else None,
        "required_run_rate": state.required_rate,
        "recent_runs": state.recent_runs,
        "recent_wickets": state.recent_wickets,
    }
