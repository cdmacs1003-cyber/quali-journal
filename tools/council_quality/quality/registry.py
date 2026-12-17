"""Content-linked editions of the regression bank. No model output is executable."""
import os
import re
from pathlib import Path

from .files import digest, load, now, plain, require, valid_id, write_json
from .gate import SEATS, canonical, text


def hash_value(x):
    return text(x) and re.fullmatch(r"[a-f0-9]{64}", x)


def validate_entry(entry):
    require(type(entry) is dict and set(entry) == {
        "summary", "rule", "sources", "test", "control", "before", "after"
    } and text(entry["summary"]) and text(entry["rule"]), "ASSET_FORMAT")
    require(type(entry["sources"]) is list and entry["sources"], "SOURCE_REQUIRED")
    for source in entry["sources"]:
        require(source["author"] in SEATS and text(source["ref"]) and hash_value(source["sha256"]),
                "SOURCE_FORMAT")
    test, control = entry["test"], entry["control"]
    for c in (test, control):
        require(set(c) == {"id", "input", "expected"} and valid_id(c["id"])
                and c["expected"] is not None, "ASSET_CASE")
    require(test["id"].casefold() != control["id"].casefold()
            and canonical(test["input"]) != canonical(control["input"]), "CONTROL_REQUIRED")
    for name in ("before", "after"):
        proof = entry[name]
        require(hash_value(proof["target"]) and text(proof["version"])
                and proof["actual"] is not None, "PROOF_REQUIRED")
        require(canonical(proof["control"]) == canonical(control["expected"]), "CONTROL_FAILED")
        require((canonical(proof["actual"]) == canonical(test["expected"])) == (name == "after"),
                "DEFECT_NOT_ISOLATED")
    require(entry["before"]["target"] != entry["after"]["target"], "SAME_BUILD")


def combine(entries):
    tests, defects = {}, {}
    for entry in entries:
        validate_entry(entry)
        for c in (entry["test"], entry["control"]):
            prev = tests.setdefault(c["id"].casefold(), c)
            require(canonical(prev) == canonical(c), "CONFLICTING_TEST_ID")
        key = digest([entry["test"]["input"], entry["test"]["expected"]])
        require(key not in defects, "REPEATED_CASE")
        defects[key] = entry
    return list(tests.values()), defects


def catalog(folder, project):
    """Check every predecessor and the externally visible tip. Not a signature."""
    plain(folder)
    head = load(folder / "HEAD.json")
    n = head["sequence"]
    require(type(n) is int and 1 <= n <= 999999 and head["project"] == project
            and hash_value(head["tip"]), "INVALID_HEAD")
    require({f.name for f in folder.iterdir()} ==
            {"HEAD.json"} | {f"{i:06}.json" for i in range(1, n + 1)}, "INCOMPLETE_BANK")
    entries, previous = [], None
    for i in range(1, n + 1):
        event = load(folder / f"{i:06}.json")
        require(event.get("schema") == 1 and event["project"] == project
                and event["sequence"] == i and event["previous"] == previous
                and type(event["entries"]) is list and event["entries"], "BROKEN_HISTORY")
        entries.extend(event["entries"])
        previous = digest(event)
    require(previous == head["tip"] and head == load(folder / "HEAD.json"), "HEAD_MISMATCH")
    tests, _ = combine(entries)
    return {"tip": previous, "entries": entries, "tests": tests, "sequence": n}


def append(folder, project, proposed):
    """Single writer. Never truncate an edition or implicitly accept an orphan."""
    folder = Path(folder)
    require(text(project) and type(proposed) is list and proposed, "NO_SUBMISSION")
    bank = catalog(folder, project) if folder.exists() else dict(sequence=0, entries=[], tip=None)
    _, seen = combine(bank["entries"])
    added = []
    for entry in proposed:
        validate_entry(entry)
        key = digest([entry["test"]["input"], entry["test"]["expected"]])
        if key in seen:
            require(canonical(entry) == canonical(seen[key]), "DUPLICATE_NEEDS_REVIEW")
            continue
        seen[key] = entry
        added.append(entry)
    if not added:
        return 0
    combine(bank["entries"] + added)
    index = bank["sequence"] + 1
    event = dict(schema=1, project=project, sequence=index, previous=bank["tip"],
                 recorded_at=now(), entries=added)
    head = dict(project=project, sequence=index, tip=digest(event))
    if index == 1:
        folder.mkdir()
    plain(folder)
    write_json(folder / f"{index:06}.json", event)
    write_json(folder / "HEAD.next", head)
    os.replace(folder / "HEAD.next", folder / "HEAD.json")
    require(catalog(folder, project)["tip"] == head["tip"], "READBACK_FAILED")
    return len(added)
