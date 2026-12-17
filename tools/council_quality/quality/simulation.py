"""Offline, intentionally fictional provider events and specimen measurements."""
import json
import tempfile
from pathlib import Path

from . import binding
from .files import child, load, read, require, sha, write_json
from .observer import LAB


KNOWN = {"changed-measurement": "HOLD", "truncated-answer": "HOLD"}
SCENARIOS = dict(KNOWN, **{
    "clean": "PASS", "missing-review": "HOLD", "interrupted": "HOLD",
    "timeout": "HOLD", "empty-answer": "HOLD", "stale-brief": "HOLD",
    "unexecuted": "HOLD", "stale-target": "HOLD", "wrong-id": "FAIL",
    "missing-and-wrong": "FAIL", "conflict": "HOLD", "unverified": "HOLD"
})


def fake_round(run, seat, variant):
    folder = run / "reviews" / seat
    folder.mkdir()
    raw = (run / "brief.md").read_bytes()
    (folder / "r1-brief.md").write_bytes(raw if variant != "stale-brief" else b"prior")
    verdict = "CONCERN" if variant == "conflict" else "CLEAR"
    answer = json.dumps(dict(seal=run.name, verdict=verdict, reason="fictional example"))
    (folder / "r1-answer.md").write_text("" if variant == "empty-answer" else answer, encoding="utf-8")
    if seat == "claude":
        events = [dict(type="result", subtype="success", is_error=False, result=answer,
                       terminal_reason="completed",
                       stop_reason="max_tokens" if variant == "truncated-answer" else "end_turn")]
    else:
        events = [dict(type="item.completed", item=dict(type="agent_message", text=answer)),
                  dict(type="turn.completed")]
    (folder / "r1-events.jsonl").write_text("\n".join(map(json.dumps, events)), encoding="utf-8")
    error = variant if variant in ("timeout", "interrupted") else None
    write_json(folder / "meta.json", dict(seat=seat, rounds=[
        dict(round=1, mode="read", ok=not error, error=error)]))


def trial(variant, api=binding):
    require(variant in SCENARIOS, "UNKNOWN_SCENARIO")
    with tempfile.TemporaryDirectory(prefix="quality-", dir=LAB / "tmp") as tmp:
        root = Path(tmp)
        target = root / "sample.txt"
        target.write_text("fictional", encoding="utf-8")
        p = root / "plan.json"
        write_json(p, dict(project="fixture", version="2", mode="simulated",
                           targets=["sample.txt"], reviewers=["codex", "claude"],
                           question="Fictional test only", tests=[
                               dict(id="save", input=["X", "Y"], expected=["X", "Y"])]))
        run = api.freeze(p)
        fake_round(run, "codex", "clean")
        if variant not in ("missing-review", "missing-and-wrong"):
            fake_round(run, "claude", variant)
        if variant == "unverified":
            api.record(run, "save", state="NOT_VERIFIED")
        elif variant != "unexecuted":
            mismatch = variant in ("wrong-id", "missing-and-wrong", "changed-measurement")
            api.record(run, "save", ["X", "Z"] if mismatch else ["X", "Y"])
        if variant == "changed-measurement":
            # Deliberately change only this disposable specimen, never a saved run.
            file = run / "tests/save.json"
            data = load(file)
            data["actual"] = ["X", "Y"]
            file.write_text(json.dumps(data), encoding="utf-8")
        if variant == "stale-target":
            target.write_text("changed", encoding="utf-8")
        return api.check(p, run)["status"]
