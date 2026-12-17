"""Deterministic scoring of already bound local evidence. No I/O or voting."""
import json
from collections import Counter


SEATS = ("codex", "claude")
INCOMPLETE = {"NOT_EXECUTED", "NOT_VERIFIED", "TIMEOUT", "INTERRUPTED",
              "BLOCKED", "EMPTY", "ERROR", "MISSING", "STALE", "INVALID"}


def decide(current, replies, ran, fault, matched):
    if current is not True:
        return "HOLD"
    if fault is True:
        return "FAIL"
    if fault is False and replies is True and ran is True and matched is True:
        return "PASS"
    return "HOLD"


def canonical(value):
    """JSON type and list order matter. Object key order does not."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def text(x):
    return type(x) is str and bool(x.strip())


def grade(plan, seal, tests, reviews, *, current=True, blockers=()):
    """The caller checks files, events, and run identity before supplying records.

    A declared success flag is not an observation. A review concern needs
    investigation. Only a current, executed mismatch proves a failure.
    """
    issues = list(blockers)
    expected = {}
    matched, failed, received, clear = set(), set(), set(), set()
    if not text(seal) or current is not True:
        issues.append("TARGET:STALE")
        current = False
    for case in plan:
        if (type(case) is not dict or not text(case.get("id"))
                or case["id"] in expected or case.get("expected") is None):
            issues.append("PLAN:INVALID")
            current = False
            continue
        expected[case["id"]] = case["expected"]
    if not expected:
        issues.append("PLAN:EMPTY")

    def valid(records, required, kind, done):
        counts = Counter()
        for row in records:
            if type(row) is not dict or not text(row.get("id")) or row["id"] not in required:
                issues.append(kind + ":UNEXPECTED")
                continue
            key = row["id"]
            counts[key] += 1
            if current is not True or row.get("seal") != seal:
                issues.append(key + ":STALE")
                continue
            state = row.get("state")
            if state != done:
                issues.append(key + ":" + (state if text(state) and state in INCOMPLETE else "INVALID"))
                continue
            yield key, row
        for key in required:
            if not counts[key]:
                issues.append(key + ":MISSING")
            elif counts[key] > 1:
                issues.append(key + ":DUPLICATE")

    for key, row in valid(tests, expected, "TEST", "EXECUTED"):
        if row.get("actual") is None:
            issues.append(key + ":NOT_VERIFIED")
        elif canonical(row["actual"]) != canonical(expected[key]):
            failed.add(key)
            issues.append(key + ":MISMATCH")
        else:
            matched.add(key)
    for seat, row in valid(reviews, SEATS, "REVIEW", "RECEIVED"):
        if not text(row.get("reason")) or row.get("verdict") not in ("CLEAR", "CONCERN", "HOLD"):
            issues.append(seat + ":INVALID")
            continue
        received.add(seat)
        if row["verdict"] == "CLEAR":
            clear.add(seat)
        else:
            issues.append(seat + ":" + row["verdict"])
    status = decide(current, len(clear) == len(SEATS), set(expected) == matched | failed,
                    bool(failed), not issues and set(expected) == matched)
    return {"status": status, "issues": sorted(set(issues)), "received": sorted(received),
            "matched": sorted(matched - failed), "failed": sorted(failed),
            "required": list(expected), "product_acceptance": "NOT_GRANTED"}
