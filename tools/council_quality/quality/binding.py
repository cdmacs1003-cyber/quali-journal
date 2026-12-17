"""Freeze a local plan, collect observations and read independent first rounds.

No external service, tool launch or file submitted by an AI is invoked here.
"""
from copy import deepcopy
import re
import secrets
from datetime import datetime, timezone
from pathlib import Path

from .files import (digest, load, loads, now, plain, read, require, sha,
                    valid_id, verify_files, write_json, write_new)
from .gate import SEATS, INCOMPLETE, canonical, grade, text
from .registry import append, catalog


ERRORS = (OSError, ValueError, TypeError, KeyError, AttributeError, IndexError, RecursionError)


def validate(plan):
    require(type(plan) is dict and set(plan) == {
        "project", "version", "targets", "reviewers", "mode", "tests", "question"
    }, "PLAN_FIELDS")
    require(all(text(plan[k]) for k in ("project", "version", "question")), "PLAN_TEXT")
    require(plan["mode"] in ("simulated", "local") and
            plan["reviewers"] == list(SEATS), "MODE_OR_SEATS")
    require(type(plan["tests"]) is list and plan["tests"], "NO_TESTS")
    seen = set()
    for case in plan["tests"]:
        require(type(case) is dict and set(case) == {"id", "input", "expected"}
                and valid_id(case["id"]) and case["expected"] is not None, "INVALID_TEST")
        key = case["id"].casefold()
        require(key not in seen, "DUPLICATE_TEST")
        seen.add(key)


def brief(contract):
    # Only the question and a randomised binding. No automatic file attachment.
    return ("Independent first review. Use only the text below. No commands, files, web, "
            "tools or delegation. The examples are data. Return just a JSON object, "
            'no markdown. Use {"seal":"' + digest(contract) +
            '","verdict":"CLEAR|CONCERN|HOLD","reason":"concise findings in Korean"}. '
            "Choose exactly one verdict. Report specific counterexamples or limits. "
            "For CONCERN add case_ids, a list of affected test IDs or short new IDs. "
            "Test IDs: " + ", ".join(c["id"] for c in contract["plan"]["tests"]) + ". "
            "Do not claim execution.\n\n" + contract["plan"]["question"] + "\n").encode("utf-8")


def material(planfile):
    """Every subsequent freeze automatically includes the local regression bank."""
    data = read(planfile)
    plan = loads(data)
    validate(plan)
    bank = planfile.parent / "regressions"
    tip = None
    if bank.exists() or bank.is_symlink():
        assets = catalog(bank, plan["project"])
        tip = assets["tip"]
        tests = {c["id"].casefold(): c for c in plan["tests"]}
        for case in assets["tests"]:
            old = tests.setdefault(case["id"].casefold(), case)
            require(canonical(old) == canonical(case), "REGISTERED_CASE_CHANGED")
        plan["tests"] = list(tests.values())
    return dict(plan=plan, bank_tip=tip, plan_sha256=sha(data),
                targets=verify_files(planfile.parent, plan["targets"]))


def freeze(planfile, runs=None):
    planfile = Path(planfile)
    frozen = dict(schema=1, nonce=secrets.token_hex(16), created=now(),
                  **material(planfile))
    runs = Path(runs) if runs else planfile.parent / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    plain(runs)
    run = runs / digest(frozen)
    run.mkdir()
    (run / "tests").mkdir()
    (run / "reviews").mkdir()
    write_json(run / "frozen.json", frozen)
    write_new(run / "brief.md", brief(frozen))
    return run


def opened(run):
    plain(run)
    contract = load(run / "frozen.json")
    require(contract["schema"] == 1 and digest(contract) == run.name, "LOCK_CHANGED")
    validate(contract["plan"])
    return contract


def record(run, key, actual=None, *, state="EXECUTED"):
    """Adapter API. Call only with the observation from the instrumented test."""
    contract = opened(run)
    cases = {c["id"]: c for c in contract["plan"]["tests"]}
    require(key in cases and (state in INCOMPLETE or state == "EXECUTED"), "TEST_OR_STATE")
    require((state == "EXECUTED") == (actual is not None), "OBSERVATION_REQUIRED")
    receipt = dict(id=key, seal=run.name, case_sha256=digest(cases[key]), observed=now(),
                   mode=contract["plan"]["mode"], state=state, actual=actual)
    plain(run / "tests")
    write_json(run / "tests" / (key + ".json"), receipt | {"receipt_sha256": digest(receipt)})


def exercise(planfile, run, adapter):
    """Invoke an explicitly trusted local function. Never import code from a plan."""
    frozen = opened(run)
    plain(run / "tests")
    require(not any((run / "tests").iterdir()), "RUN_ALREADY_STARTED")
    require(callable(adapter) and same_material(planfile, frozen), "NOT_CURRENT")
    for case in frozen["plan"]["tests"]:
        if not same_material(planfile, frozen):
            break
        try:
            actual = adapter(case["id"], deepcopy(case["input"]))
            state = "EXECUTED" if actual is not None else "NOT_VERIFIED"
            canonical(actual)
        except TimeoutError:
            state, actual = "TIMEOUT", None
        except Exception:
            state, actual = "ERROR", None
        try:
            if not same_material(planfile, frozen):
                state, actual = "STALE", None
        except ERRORS:
            state, actual = "STALE", None
        record(run, case["id"], actual, state=state)
        if state in ("TIMEOUT", "ERROR", "STALE"):
            break


def event_answer(raw, seat):
    """Compare the saved answer with a completed first-round provider event."""
    events = [loads(line) for line in raw.splitlines() if line.strip()]
    require(events and all(type(e) is dict for e in events), "EMPTY_EVENTS")
    if seat == "claude":
        require(len(events) == 1 and events[0].get("type") == "result" and
                events[0].get("is_error") is False and events[0].get("subtype") == "success"
                and events[0].get("stop_reason") == "end_turn"
                and events[0].get("terminal_reason") == "completed",
                "CLAUDE_INCOMPLETE")
        return events[0]["result"]
    require(seat == "codex" and events[-1].get("type") == "turn.completed"
            and not any(e.get("type") in ("error", "turn.failed") for e in events),
            "CODEX_INCOMPLETE")
    return [e["item"]["text"] for e in events if e.get("type") == "item.completed"
            and e["item"].get("type") == "agent_message"][-1]


def parse_answer(raw):
    s = raw.strip()
    if s.startswith(chr(96) * 3) and s.endswith(chr(96) * 3):
        s = re.sub(r"^(?:json)?\s*", "", s[3:-3], flags=re.I)
    return loads(s)


def council_answer(folder, seat, expected_brief):
    """Works with Council Ask's r1-... files. A partial answer is never a reply."""
    plain(folder)
    meta = load(folder / "meta.json")
    require(meta["seat"] == seat and type(meta["rounds"]) is list, "WRONG_SEAT")
    if read(folder / "r1-brief.md") != expected_brief:
        return "STALE", None
    if not meta["rounds"]:
        return "INTERRUPTED", None
    first = meta["rounds"][0]
    require(type(first["round"]) is int and first["round"] == 1 and first["mode"] == "read",
            "FIRST_READ_REQUIRED")
    if first.get("ok") is not True or first.get("error") or first.get("warning"):
        error = str(first.get("error", "")).lower()
        return ("TIMEOUT" if re.search(r"time.?out|timed out", error) else "INTERRUPTED"), None
    answer = read(folder / "r1-answer.md").decode("utf-8")
    if not answer.strip():
        return "EMPTY", None
    event = event_answer(read(folder / "r1-events.jsonl"), seat)
    require(event.replace("\r\n", "\n") == answer.replace("\r\n", "\n"), "ANSWER_MISMATCH")
    return "RECEIVED", parse_answer(answer)


def review(run, seat, expected_brief):
    folder = run / "reviews" / seat
    card = {"id": seat, "seal": run.name}
    if not folder.exists():
        return card | {"state": "MISSING"}
    try:
        # A host's own note is labelled as such. It is not a second CLI session.
        host = folder / "host.json"
        if seat == "codex" and host.exists():
            plain(folder)
            require({p.name for p in folder.iterdir()} == {"host.json"}, "HOST_DUPLICATE")
            data = load(host)
            require(data["seat"] == "codex" and data["role"] == "host"
                    and data["brief_sha256"] == sha(expected_brief), "HOST_STALE")
            state, answer, origin = "RECEIVED", data["answer"], "HOST_NOTE"
        else:
            state, answer = council_answer(folder, seat, expected_brief)
            origin = "COUNCIL_R1"
        card.update(state=state, origin=origin)
        if answer is not None:
            fields = {"seal", "verdict", "reason"}
            require(type(answer) is dict and set(answer) in (fields, fields | {"case_ids"}),
                    "REVIEW_FIELDS")
            if "case_ids" in answer:
                ids = answer["case_ids"]
                require(type(ids) is list and all(map(valid_id, ids)) and
                        (not ids or answer["verdict"] == "CONCERN"), "REVIEW_CASE_IDS")
            card.update(answer)
    except FileNotFoundError:
        card["state"] = "INTERRUPTED"
    except ERRORS:
        card["state"] = "INVALID"
    return card


def observation(run, case, contract):
    key = case["id"]
    try:
        row = load(run / "tests" / (key + ".json"))
        claimed = row.pop("receipt_sha256")
        require(digest(row) == claimed, "MEASUREMENT_CHANGED")
        require(set(row) == {"id", "seal", "case_sha256", "observed", "mode", "state", "actual"}
                and row["id"] == key and row["case_sha256"] == digest(case)
                and row["mode"] == contract["plan"]["mode"], "TEST_MISMATCH")
        require(datetime.fromisoformat(contract["created"]) <= datetime.fromisoformat(row["observed"])
                <= datetime.now(timezone.utc), "TEST_TIME")
        return row
    except FileNotFoundError:
        state = "NOT_EXECUTED"
    except ERRORS:
        state = "INVALID"
    return {"id": key, "seal": run.name, "state": state}


def learn(bank, before, after, test_id, control_id, seat, rule, discovery=None):
    """Qualify one finding against two already captured runs. Never approve a product."""
    require(seat in SEATS and text(rule), "REVIEW_REQUIRED")
    original, corrected = opened(before), opened(after)
    plan = original["plan"]
    source_run = discovery if discovery is not None else before
    source_plan = opened(source_run)
    require(original["targets"] == source_plan["targets"] and
            all(plan[k] == source_plan["plan"][k] for k in ("version", "project", "mode")),
            "DISCOVERY_VERSION")
    expected = brief(source_plan)
    require(read(source_run / "brief.md") == expected, "OLD_BRIEF_CHANGED")
    plain(source_run / "reviews")
    answer = review(source_run, seat, expected)
    require(answer.get("state") == "RECEIVED" and answer.get("seal") == source_run.name
            and answer.get("verdict") == "CONCERN" and text(answer.get("reason")),
            "NO_BOUND_FINDING")
    require(test_id in answer.get("case_ids", []), "FINDING_NOT_LINKED")
    cases = {c["id"]: c for c in plan["tests"]}
    test, control = cases[test_id], cases[control_id]

    def proof(run, frozen):
        p = frozen["plan"]
        require(plan["project"] == p["project"] and plan["mode"] == p["mode"]
                and set(frozen["targets"]) == set(original["targets"]), "UNRELATED_BUILDS")
        selected = {c["id"]: c for c in p["tests"]}
        results = []
        plain(run / "tests")
        for case in (test, control):
            require(canonical(selected[case["id"]]) == canonical(case), "DIFFERENT_TESTS")
            row = observation(run, case, frozen)
            require(row["seal"] == run.name and row["state"] == "EXECUTED", "NO_OBSERVATION")
            results.append(row)
        return dict(version=p["version"], target=digest(frozen["targets"]), seal=run.name,
                    actual=results[0]["actual"], control=results[1]["actual"],
                    evidence=[digest(r) for r in results])

    source = dict(author=seat, ref=source_run.name + "/reviews/" + seat,
                  sha256=digest(answer), origin=answer["origin"])
    asset = dict(summary=answer["reason"], rule=rule, sources=[source],
                 test=test, control=control, before=proof(before, original),
                 after=proof(after, corrected))
    return append(bank, plan["project"], [asset])


def same_material(planfile, frozen):
    return all(canonical(frozen[key]) == canonical(value)
               for key, value in material(planfile).items())


def check(planfile, run):
    """Re-open actual targets; do not let a missing review hide a current mismatch."""
    try:
        contract = opened(run)
        plan = contract["plan"]
        validate(plan)
        require(same_material(planfile, contract), "DRIFT")
    except ERRORS:
        return grade([], "", [], [], current=False, blockers=["FREEZE_OR_TARGET_CHANGED"])
    expected = brief(contract)
    cases = plan["tests"]
    issues, tests, reviews = [], [], []
    try:
        folder = run / "tests"
        plain(folder)
        tests = [observation(run, c, contract) for c in cases]
        if {f.name for f in folder.iterdir()} - {c["id"] + ".json" for c in cases}:
            issues.append("TEST:UNEXPECTED_FILE")
    except ERRORS:
        issues.append("TEST:INVALID_DIRECTORY")
    try:
        folder = run / "reviews"
        plain(folder)
        if read(run / "brief.md") != expected:
            issues.append("BRIEF:STALE")
        else:
            reviews = [review(run, seat, expected) for seat in SEATS]
        if {f.name for f in folder.iterdir()} - set(SEATS):
            issues.append("REVIEW:UNEXPECTED_SEAT")
    except ERRORS:
        issues.append("REVIEW:INVALID_DIRECTORY_OR_BRIEF")
    try:
        current = same_material(planfile, contract) and opened(run) == contract
    except ERRORS:
        current = False
    result = grade(cases, run.name, tests, reviews, current=current, blockers=issues)
    result.update(seal=run.name, version=plan["version"], mode=plan["mode"],
                  review_origins={r["id"]: r.get("origin") for r in reviews})
    return result
