"""Counterexamples from a single independent review. No provider is contacted.

These are regression guards, not automatically counted as confirmed bugs.
A malformed record must not erase a *different* correctly bound mismatch.
"""
import json
import tempfile
from pathlib import Path

from .binding import check, freeze, record
from .files import digest, load, write_json
from .observer import LAB
from .simulation import fake_round

# ID of the original claim, human-readable trigger, observation required.
PROBES = {
    "unknown-test": ("wrong-id", "목록에 없는 시험 번호로 저장", "HOLD", "save:NOT_EXECUTED"),
    "renamed-test": ("wrong-id", "시험 수는 같지만 파일 번호를 바꿈", "HOLD", "TEST:UNEXPECTED_FILE"),
    "unknown-finding": ("wrong-id", "검토자가 새 반례 번호를 제안", "HOLD", "claude:CONCERN"),
    "codex-no-message": ("codex-no-message", "종료 기록만 있고 실제 메시지 없음", "HOLD", "codex:INVALID"),
    "claude-no-result": ("codex-no-message", "답변 결과 필드가 없음", "HOLD", "claude:INVALID"),
    "claude-bad-type": ("codex-no-message", "문자열이 아닌 답변 결과", "HOLD", "claude:INVALID"),
    "naive-time": ("naive-time", "측정 시각에 시간대가 없음", "HOLD", "save:INVALID")
}
for _case in ("codex-no-message", "claude-no-result", "claude-bad-type", "naive-time"):
    _claim, _title, _, _issue = PROBES[_case]
    PROBES[_case + "-plus"] = (_claim, _title + " + 다른 시험의 확정 오류", "FAIL", _issue)


def probe(key):
    name = key.removesuffix("-plus")
    with tempfile.TemporaryDirectory(prefix="quality-", dir=LAB / "tmp") as tmp:
        root = Path(tmp)
        (root / "subject.txt").write_text("sample", encoding="utf-8")
        plan = root / "plan.json"
        write_json(plan, dict(
            project="fixture", version="1", mode="simulated", targets=["subject.txt"],
            reviewers=["codex", "claude"], question="Fictional example only.",
            tests=[dict(id="save", input=["X", "Y"], expected=["X", "Y"]),
                   dict(id="retry", input=["X", "X"], expected=["X"])]))
        run = freeze(plan)
        fake_round(run, "codex", "clean")
        fake_round(run, "claude", "clean")
        if name == "unknown-test":
            try:
                record(run, "other", ["X", "Y"])
            except ValueError as error:
                if str(error) != "TEST_OR_STATE":
                    raise
            else:
                return {"status": "ACCEPTED_UNKNOWN_ID", "issue_present": False}
        else:
            record(run, "save", ["X", "Y"])
        record(run, "retry", ["Z"] if key.endswith("-plus") else ["X"])
        save = run / "tests/save.json"
        codex = run / "reviews/codex/r1-events.jsonl"
        claude = run / "reviews/claude/r1-events.jsonl"
        if name == "renamed-test":
            save.rename(run / "tests/other.json")
        elif name == "unknown-finding":
            event = load(claude)
            event["result"] = json.dumps(dict(seal=run.name, verdict="CONCERN",
                                               reason="possible new issue", case_ids=["future"]))
            (claude.parent / "r1-answer.md").write_text(event["result"], encoding="utf-8")
            claude.write_text(json.dumps(event), encoding="utf-8")
        elif name == "codex-no-message":
            codex.write_text('{"type":"turn.completed"}', encoding="utf-8")
        elif name.startswith("claude-"):
            event = load(claude)
            if name == "claude-no-result":
                del event["result"]
            else:
                event["result"] = []
            claude.write_text(json.dumps(event), encoding="utf-8")
        elif name == "naive-time":
            data = load(save)
            del data["receipt_sha256"]
            data["observed"] = data["observed"].split("+")[0]
            # Recompute only in the disposable fixture to reach the timestamp check.
            data["receipt_sha256"] = digest(data)
            save.write_text(json.dumps(data), encoding="utf-8")
        result = check(plan, run)
        return dict(status=result["status"], issue_present=PROBES[key][3] in result["issues"],
                    failed=result["failed"])


def wanted(key):
    return dict(status=PROBES[key][2], issue_present=True,
                failed=["retry"] if key.endswith("-plus") else [])
