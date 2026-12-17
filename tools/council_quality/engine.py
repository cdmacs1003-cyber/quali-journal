"""Run the entire registry, including all known failures, on the current source."""
from collections import Counter
from pathlib import Path

from quality.files import digest, load, now, read, sha, verify_files
from adapters import Suite
from intake import collect, settle
from ledger import Registry, same
from runtime import HERE, ROOT, SOURCES, need

PROGRAM = ["runtime.py", "run.py", "adapters.py", "intake.py", "ledger.py", "engine.py",
           "selftest.py", "feedback.json", "checks.json"] + SOURCES


def evaluate(reg, suite, *, sync=False, simulated=False, base=None):
    program = verify_files(HERE, PROGRAM)
    issues, changes = [], []
    if base:
        reg.compare_git(base)
    cases, current = collect(reg, suite, sync, issues, changes, simulated=simulated)
    rows = suite.execute(cases)
    need(verify_files(HERE, PROGRAM) == program and suite.measure() == suite.pins, "DRIFT")
    if sync:
        settle(reg, suite, rows, cases, current, changes, issues)
        reg = reg.commit(changes)
    latest = Registry(reg.folder, reg.work)
    need(same(reg.head(), latest.head()) and same(reg.cases, latest.cases), "CONCURRENT_EDIT")
    need(set(rows) >= set(reg.cases), "SKIPPED_TESTS")
    issues += reg.issues()
    counts = Counter(r["status"] for r in rows.values())
    status = ("FAIL" if counts["FAIL"] else "HOLD" if issues or counts["HOLD"]
              or counts["PASS"] != len(cases) else "PASS")
    result = dict(schema=1, status=status, scope="QLIB_DEVELOPMENT_REGRESSION",
                  rules_sha256=digest(cases), program=program, subjects=suite.pins,
                  kit=digest(program), ledger=reg.head(), issues=sorted(set(issues)), rows=rows,
                  counts=dict(counts), groups=dict(Counter(c["adapter"] for c in cases.values())),
                  required=sorted(reg.cases), executed=sorted(k for k,r in rows.items() if "actual" in r),
                  matched=sorted(k for k,r in rows.items() if r["status"] == "PASS"),
                  failed=sorted(k for k,r in rows.items() if r["status"] == "FAIL"),
                  unresolved=sorted([list(k) for k in reg.pending]),
                  red=len(reg.red), fixed=len(reg.fixed), unique_registered=len({r["case"]["id"] for r in reg.red.values()}),
                  imported_findings=sorted(reg.imported), synthetic_prevention=sorted(reg.guards),
                  integration_regressions=sorted(reg.integration),
                  cumulative_review_receipts=len(reg.replies), reconciled_rounds=len(reg.reconciled),
                  external_calls=0, authorization="NOT_GRANTED", product_acceptance="NOT_GRANTED",
                  independent_approval="NOT_INFERRED")
    return result, [a["kind"] for a in changes]


def summary(result, changes):
    out = {k:v for k,v in result.items() if k not in
           ("program", "subjects", "required", "executed", "matched", "rows", "kit")}
    out.update(required_count=len(result["required"]), executed_count=len(result["executed"]),
               matched_count=len(result["matched"]), changes=changes,
               incomplete=[k for k,r in result["rows"].items() if r["status"] == "HOLD"])
    return out
