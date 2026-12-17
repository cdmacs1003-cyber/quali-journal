"""QLIB development command. Exit 0 is scoped regression success only, 2 HOLD, 3 FAIL."""
from pathlib import Path
import argparse
import json
import os
import re
import sys
import subprocess

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from runtime import ROOT, need, runtime


def revision():
    """Pin the source commit when available. Hashes still identify uncommitted tested inputs."""
    if not (ROOT / ".git").exists():
        return None
    proc = subprocess.run(["git", "--no-optional-locks", "rev-parse", "--verify", "HEAD"],
                          cwd=ROOT, capture_output=True, text=True, timeout=15)
    value = proc.stdout.strip()
    need(proc.returncode == 0 and re.fullmatch(r"[a-f0-9]{40}(?:[a-f0-9]{24})?", value),
         "REVISION_NOT_VERIFIED")
    return value


def main():
    cli = argparse.ArgumentParser(description="QLIB Council regression checks (offline)")
    cmd = cli.add_subparsers(dest="action", required=True)
    check = cmd.add_parser("check", help="Always run the complete registered test list.")
    check.add_argument("--ci", action="store_true", help="Verify the published checks on this checkout")
    check.add_argument("--base", help="Prior commit to compare against")
    check.add_argument("--json", action="store_true", help="Show exact IDs and actual results")
    a = cli.parse_args()
    with runtime(ci=True):
        from quality.files import now, digest
        from adapters import Suite
        from engine import evaluate, summary
        from ledger import Registry
        started = now()
        reg, suite, commit = Registry(), Suite(), revision()
        base = a.base
        if os.getenv("GITHUB_ACTIONS") == "true":
            base = base or os.getenv("QLIB_COUNCIL_BASE")
            need(base, "BASE_COMMIT_REQUIRED")
            if os.getenv("GITHUB_SHA"):
                need(commit == os.getenv("GITHUB_SHA"), "CHECKOUT_MISMATCH")
        result, changes = evaluate(reg, suite, base=base)
        need(revision() == commit and suite.measure() == result["subjects"], "CHECKOUT_CHANGED")
        result["edition"] = dict(commit=commit, previous=base,
                                 scope="TESTED_INPUTS_ONLY", subject_sha256=digest(result["subjects"]))
        output = dict(result, changes=changes) if a.json else summary(result, changes)
        output["executed_at"] = started
        print(json.dumps(output, ensure_ascii=False, indent=2))
        return {"PASS": 0, "HOLD": 2, "FAIL": 3}[result["status"]]


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        code = str(exc) if type(exc) is ValueError and re.fullmatch("[A-Z_0-9]{1,80}", str(exc)) else type(exc).__name__
        print(json.dumps(dict(status="HOLD", issue=code, product_acceptance="NOT_GRANTED")))
        sys.exit(2)
