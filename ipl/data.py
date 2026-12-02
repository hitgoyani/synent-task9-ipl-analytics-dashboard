"""Download or import an archive, then publish validated datasets atomically."""

import argparse
import csv
import hashlib
import json
import re
import shutil
import tempfile
import uuid
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

from .cricket import CONTEXT, FEATURE_VERSION, NUMERIC
from .names import GROUNDS, KNOWN_TEAMS
from .parser import parse_match

ROOT = Path(__file__).resolve().parents[1]
URL = "https://cricsheet.org/downloads/ipl_json.zip"
SCHEMA = "ipl-regulation-v1"
OUTPUTS = ("matches.csv", "states.csv", "quality.json")
STATE_COLUMNS = ("match_id", "date", "season", "event_id", *CONTEXT, *NUMERIC, "label")


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf8",
        newline="\n",
    )


def publish_json(path, value):
    temp = path.with_name(uuid.uuid4().hex + ".tmp")
    try:
        write_json(temp, value)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def processor_hash():
    h = hashlib.sha256()
    for name in ("cricket.py", "names.py", "grounds.json", "parser.py", "data.py"):
        # Line endings can differ across checkouts.
        h.update(Path(__file__).with_name(name).read_text(encoding="utf8").encode())
    return h.hexdigest()


def members(archive):
    names = archive.namelist()
    if len(set(names)) != len(names):
        raise ValueError("duplicate_archive_member")
    matches = []
    for entry in archive.infolist():
        if entry.file_size > 8_000_000 or not re.fullmatch(
            r"(?:[0-9]+\.json|README\.txt|LICENSE\.txt)", entry.filename
        ):
            raise ValueError(f"unexpected_archive_member: {entry.filename!r}")
        if entry.filename.endswith(".json"):
            matches.append(entry.filename)
    if not matches or sum(e.file_size for e in archive.infolist()) > 2_000_000_000:
        raise ValueError("invalid_archive_size")
    return sorted(matches)


def download(root, refresh=False):
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    pointer = raw / "current.json"
    if pointer.exists() and not refresh:
        meta = json.loads(pointer.read_text())
        saved = raw / (meta["sha256"] + ".zip")
        if digest(saved) != meta["sha256"]:
            raise ValueError("raw_checksum_mismatch")
        return saved
    with tempfile.TemporaryDirectory(dir=raw) as temp:
        archive_path = Path(temp) / "download.zip"
        with urlopen(URL, timeout=60) as response, archive_path.open("wb") as dest:
            shutil.copyfileobj(response, dest)
        with zipfile.ZipFile(archive_path) as archive:
            members(archive)
            if archive.testzip() is not None:
                raise ValueError("archive_crc_failure")
        sha = digest(archive_path)
        path = raw / (sha + ".zip")
        archive_path.replace(path)
        meta = {
            "source_url": URL,
            "downloaded_utc": datetime.now(timezone.utc).isoformat(),
            "sha256": sha,
        }
        publish_json(raw / (sha + ".json"), meta)
        publish_json(pointer, meta)
        return path


def current(root, verify=True):
    base = root / "processed"
    pointer = json.loads((base / "current.json").read_text())
    folder = base / pointer["generation"]
    meta = json.loads((folder / "manifest.json").read_text())
    if (
        meta["processor_sha256"] != processor_hash()
        or meta["schema"] != SCHEMA
        or meta["feature_version"] != FEATURE_VERSION
    ):
        raise ValueError("processor_changed: rebuild the dataset")
    if verify and any(digest(folder / n) != meta["outputs"][n] for n in OUTPUTS):
        raise ValueError("processed_checksum_mismatch")
    return folder, meta


def write_tables(source, dest):
    counts, labels, match_labels, seasons, venues, teams, outcomes = (Counter() for _ in range(7))
    signatures = set()
    with (
        zipfile.ZipFile(source) as archive,
        (dest / "states.csv").open("w", newline="", encoding="utf8") as sf,
        (dest / "matches.csv").open("w", newline="", encoding="utf8") as mf,
    ):
        sw = csv.DictWriter(sf, STATE_COLUMNS)
        sw.writeheader()
        mw = None
        for name in members(archive):
            # Read members in place. CRC is checked by ZipFile.read.
            match_id = name[:-5]
            try:
                match = json.loads(archive.read(name))
            except (UnicodeError, json.JSONDecodeError) as exc:
                raise ValueError(f"invalid_json: {name}") from exc
            rec, states = parse_match(match_id, match)
            if rec["team1"] and rec["team2"] and rec["date"]:
                signature = (rec["date"], *sorted((rec["team1"], rec["team2"])))
                if signature in signatures:
                    raise ValueError(
                        f"possible_duplicate_match: {signature}; inspect both source IDs"
                    )
                signatures.add(signature)
            if mw is None:
                mw = csv.DictWriter(mf, rec.keys())
                mw.writeheader()
            mw.writerow(rec)
            sw.writerows(states)
            counts[rec["ml_status"]] += 1
            outcomes[rec["outcome"]] += 1
            venues[rec["venue"] or "(missing)"] += 1
            teams.update([rec["team1"] or "(missing)", rec["team2"] or "(missing)"])
            seasons[rec["season"] or "(missing)"] += 1
            if states:
                label = states[0]["label"]
                match_labels[label] += 1
                labels[label] += len(states)
    quality = dict(
        matches=sum(counts.values()),
        live_states=sum(labels.values()),
        ml_status=counts,
        matches_by_label=match_labels,
        states_by_label=labels,
        matches_by_outcome=outcomes,
        matches_by_season=seasons,
        matches_by_venue=venues,
        team_appearances=teams,
        unrecognized_teams=sorted(set(teams) - KNOWN_TEAMS),
        unrecognized_venues=sorted(set(venues) - {g["name"] for g in GROUNDS.values()}),
    )
    write_json(dest / "quality.json", quality)


def build(source, root, force=False, expected_sha=None):
    source, root = Path(source), Path(root)
    sha = digest(source)
    if expected_sha and sha != expected_sha.lower():
        raise ValueError("source_checksum_mismatch")
    code = processor_hash()
    base = root / "processed"
    base.mkdir(parents=True, exist_ok=True)
    if not force and (base / "current.json").exists():
        try:
            folder, meta = current(root)
            if meta["archive_sha256"] == sha:
                return folder
        except (FileNotFoundError, ValueError, KeyError):
            pass
    with tempfile.TemporaryDirectory(dir=base) as temp:
        stage = Path(temp) / "generation"
        stage.mkdir()
        write_tables(source, stage)
        if digest(source) != sha:
            raise ValueError("source_changed_during_build")
        provenance = {
            "source_url": URL,
            "downloaded_utc": None,
            "acquisition": "local archive, retrieval time unknown",
        }
        receipt = root / "raw" / (sha + ".json")
        if receipt.exists():
            provenance.update(json.loads(receipt.read_text()), acquisition="download")
        outputs = {name: digest(stage / name) for name in OUTPUTS}
        dataset_id = hashlib.sha256((SCHEMA + FEATURE_VERSION + sha + code).encode()).hexdigest()
        write_json(
            stage / "manifest.json",
            dict(
                schema=SCHEMA,
                feature_version=FEATURE_VERSION,
                dataset_id=dataset_id,
                archive_sha256=sha,
                processor_sha256=code,
                outputs=outputs,
                provenance=provenance,
            ),
        )
        generation = f"{dataset_id[:16]}-{uuid.uuid4().hex[:12]}"
        folder = base / generation
        stage.rename(folder)
        publish_json(base / "current.json", {"generation": generation})
    return folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["download", "refresh", "build"])
    parser.add_argument("--archive", type=Path, help="Existing IPL ZIP to process offline")
    parser.add_argument("--sha256", help="Required archive SHA-256, if known")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    root = ROOT / "data"
    if args.action != "build":
        print(download(root, refresh=args.action == "refresh"))
        return
    if args.archive:
        source = args.archive
    elif (root / "raw/current.json").exists():
        source = download(root)
    else:
        parser.exit(2, "Run python -m ipl.data download first or pass --archive PATH.\n")
    folder = build(source, root, args.force, args.sha256)
    print(folder)
    print((folder / "quality.json").read_text())


if __name__ == "__main__":
    main()
