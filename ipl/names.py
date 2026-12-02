"""Conservative franchise and ground aliases. Raw names remain in matches.csv."""

import json
from pathlib import Path

TEAMS = {
    "Kings XI Punjab": "Punjab Kings",
    "Delhi Daredevils": "Delhi Capitals",
    "Royal Challengers Bangalore": "Royal Challengers Bengaluru",
    "Rising Pune Supergiants": "Rising Pune Supergiant",
}
KNOWN_TEAMS = {
    "Mumbai Indians",
    "Kolkata Knight Riders",
    "Chennai Super Kings",
    "Rajasthan Royals",
    "Royal Challengers Bengaluru",
    "Sunrisers Hyderabad",
    "Delhi Capitals",
    "Punjab Kings",
    "Gujarat Titans",
    "Deccan Chargers",
    "Lucknow Super Giants",
    "Pune Warriors",
    "Gujarat Lions",
    "Rising Pune Supergiant",
    "Kochi Tuskers Kerala",
}
GROUNDS = json.loads(Path(__file__).with_name("grounds.json").read_text(encoding="utf8"))
VENUES = {
    name: ground["name"]
    for ground in GROUNDS.values()
    for name in [ground["name"], *ground["aliases"]]
}


def canonical(value, aliases):
    if not isinstance(value, str):
        return ""
    name = " ".join(value.split())
    return aliases.get(name, name)
