"""Offline Council experiment. Run only in a disposable checkout of the test branch."""
import json
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from runtime import ROOT, need, runtime

BASE = "c442819ff498042d11b046e126b08610bf071186"
BRANCH = "ci/council-synthetic-67-20261218"
CATALOG = "2e113233ef4fa571e6a1b29444697b554018d0cdd317d4f9ace3b8c611cc4297"
CASE = "F13-auto-text-empty"
CONTROL = "F13-normal"
CONTROLS = ("EVIDENCE-changed-answer", "EVIDENCE-long-path",
            "EVIDENCE-missing-repro", "EVIDENCE-unlinked")
ISOLATION = "EVIDENCE-control-isolation"
STAGE = "tools/council_quality/trial67.txt"
CHECKS = "tools/council_quality/checks.json"
LEDGER = "tools/council_quality/ledger.py"
STAGES = ("register", "fixed", "recurred")


def git(*args):
    return subprocess.check_output(["git", "--no-optional-locks", *args],
                                   cwd=ROOT, timeout=25).decode().strip()


def verify_host(stage):
    need(ROOT == Path.cwd() and stage in STAGES, "WRONG_WORKSPACE")
    if os.getenv("GITHUB_ACTIONS") != "true":
        need(ROOT.name.startswith("disposable-public-") and not (ROOT / ".git").exists()
             and not os.getenv("GITHUB_OUTPUT"), "DISPOSABLE_COPY_REQUIRED")
        return None, None
    head, parent = git("rev-parse", "HEAD"), git("rev-parse", "HEAD^")
    need(os.environ["GITHUB_EVENT_NAME"] == "push"
         and os.environ["GITHUB_REPOSITORY"] == "cdmacs1003-cyber/quali-journal"
         and os.environ["GITHUB_REF"] == "refs/heads/" + BRANCH
         and os.environ["PROOF_HOST"] == "github-hosted"
         and os.environ["GITHUB_SHA"] == head and os.environ["QLIB_COUNCIL_BASE"] == parent
         and not git("status", "--porcelain"), "WRONG_EDITION")
    index = STAGES.index(stage)
    need(git("rev-parse", f"HEAD~{index+1}") == BASE, "UNEXPECTED_ANCESTRY")
    if index:
        need(git("show", parent + ":" + STAGE) == STAGES[index-1], "WRONG_ORDER")
        delta = set(git("diff", "--name-only", parent, head).splitlines())
        need(delta == ({STAGE, CHECKS, LEDGER} if index == 1 else {STAGE}), "WRONG_DELTA")
    return head, parent


def discover(temp, published, product):
    """Use the public 66 as the floor for a new, synthetic append-only journal."""
    from adapters import Suite
    from intake import begin, collect, settle
    from ledger import Registry, GENESIS, insert
    from quality.files import digest, write_json
    import selftest as st

    bank, work = temp / "journal", temp / "work"
    bank.mkdir()
    work.mkdir()
    write_json(bank / "000001.json", GENESIS)
    write_json(bank / "HEAD.json", dict(n=1, tip=digest(GENESIS)))

    def reopen():
        # The public catalog carries past cases. The test journal carries only new events.
        reg = Registry(bank, work)
        for case in published.values():
            insert(reg.cases, case)
        return reg

    initial = reopen()
    need(initial.cases == published and CASE not in initial.cases, "UNEXPECTED_SEED")
    subject = Suite(product)
    folder = begin(initial, subject, "feedback", "synthetic-67", simulated=True)
    fake = st.RoundTests()
    fake.run_dir = folder
    fake.fixture = folder / "cases.json"
    fake.reply("codex", verdict="CLEAR")
    fake.reply("claude", ids=[CASE])
    reg, issues, changes = reopen(), [], []
    cases, findings = collect(reg, subject, True, issues, changes, simulated=True)
    need(findings == {(folder.name, CASE): "recipe"} and not fake.fixture.exists(),
         "EXPECTED_AUTOMATIC_DEFINITION")
    rows = subject.execute(cases)
    settle(reg, subject, rows, cases, findings, changes, issues)
    need(not issues and [x["kind"] for x in changes] ==
         ["review", "review", "red", "reconciled"], "REGISTRATION_FAILED")
    reg.commit(changes)
    saved = reopen()
    event = saved.red[folder.name, CASE]
    need(len(saved.red) == 1 and not saved.fixed and saved.cases == cases
         and len(saved.replies) == 2 and not saved.pending and not fake.fixture.exists()
         and event["source"] == "recipe" and event["control"] == CONTROL
         and event["case"]["id"] == CASE and event["definition"] == digest(cases[CASE])
         and saved.complete(folder.name) and subject.measure() == subject.pins,
         "REGISTRATION_NOT_DURABLE")
    return saved.cases, rows


def catalog_bytes(cases):
    lines = [f"  {json.dumps(k)}: " + json.dumps(v, ensure_ascii=False, sort_keys=True)
             for k, v in sorted(cases.items())]
    return ("{\n" + ",\n".join(lines) + "\n}\n").encode()


def check_cli():
    proc = subprocess.run([sys.executable, "-I", "-B", "-X", "utf8",
                           "tools/council_quality/run.py", "check", "--ci", "--json"],
                          cwd=ROOT, stdout=subprocess.PIPE, timeout=190)
    data = json.loads(proc.stdout)
    print("Council CLI", data["status"], "exit", proc.returncode,
          "failed", data.get("failed"), "issue", data.get("issue"), flush=True)
    return proc.returncode, data


def exercise(stage, head, parent, temp):
    import selftest as st
    from adapters import F13
    from ledger import Registry
    from quality.files import digest, sha
    st.configure(temp)
    good = st.reference_contract(ROOT)
    product = ROOT / F13
    catalog, ledger = ROOT / CHECKS, ROOT / LEDGER
    need(product.read_bytes() == good, "UNEXPECTED_PRODUCT")
    published = Registry().cases
    original = {k: v for k, v in published.items() if k != CASE}
    need(len(original) == 66 and digest(original) == CATALOG, "BASELINE_DRIFT")
    fault = good.replace(st.GUARD, b'if feedback_text_policy not in ("summary_or_pointer_only", ""):')
    candidate = {"register": fault, "fixed": good,
                 "recurred": fault + b"\n# synthetic next version\n"}[stage]
    edits = {}
    if stage == "register":
        need(published == original, "ALREADY_REGISTERED")
        copy = temp / "candidate"
        st.copy_subjects(ROOT, copy, candidate)
        cases, evidence = discover(temp, published, copy)
        need(set(cases) == set(original) | {CASE}, "EXTRA_REGISTRATION")
        need(catalog.read_bytes() == catalog_bytes(original), "CHECKS_FORMAT")
        old = f'RULES = "{CATALOG}"'.encode()
        new = f'RULES = "{digest(cases)}"'.encode()
        need(ledger.read_bytes().count(old) == 1, "UNKNOWN_PIN")
        # Exercise the real CLI with this generated catalog only in the disposable runner.
        edits[catalog] = catalog_bytes(cases)
        edits[ledger] = ledger.read_bytes().replace(old, new)
    else:
        cases = published
        need(len(cases) == 67 and CASE in cases, "REGISTRATION_LOST")
        if head and stage == "recurred":
            for path in (CHECKS, LEDGER):
                need(git("diff", "--name-only", parent, head, "--", path) == "", "RESEEDED")

    if stage != "fixed":
        edits[product] = candidate
    saved = {p: p.read_bytes() for p in edits}
    need(all(p.is_file() and p.resolve() == p and p.stat().st_nlink == 1 for p in saved),
         "DIRECT_FILES_ONLY")
    try:
        for p, data in edits.items():
            p.write_bytes(data)
        rc, result = check_cli()
        need(all(k.read_bytes() == v for k, v in edits.items()), "TRIAL_INPUT_DRIFT")
    finally:
        for p, data in saved.items():
            p.write_bytes(data)
    need(all(p.read_bytes() == b for p, b in saved.items()) and
         (not head or not git("status", "--porcelain")), "RESTORE_FAILED")

    rows = result["rows"]
    need(result["required"] == result["executed"] == sorted(rows) == sorted(cases)
         and len(rows) == 67 and result["rules_sha256"] == digest(cases)
         and result["subjects"]["feedback"][F13] == sha(candidate)
         and result["edition"]["commit"] == head and result["edition"]["previous"] == parent
         and not any(result[k] for k in ("changes", "issues", "unresolved", "external_calls"))
         and result["authorization"] == result["product_acceptance"] == "NOT_GRANTED",
         "INCOMPLETE_OR_STALE")
    if stage == "register":
        need(evidence == rows, "DISCOVERY_AND_CLI_DISAGREE")
    prior = {k: rows[k] for k in original}
    need(digest(prior) == "ad8295f3531695c69cb8062124274950ecc9172264d64f0b0e8190464e5cccb6"
         and all(v == dict(status="PASS", actual=original[k]["expected"]) for k, v in prior.items()),
         "CONTROL_INTERFERENCE")
    expected = dict(status="HOLD", queue_ready=False,
                    errors=["HOLD_FEEDBACK_TEXT_POLICY_SUMMARY_OR_POINTER_ONLY_REQUIRED"])
    rejected = stage != "fixed"
    observed = dict(status="READY", queue_ready=True, errors=[]) if rejected else expected
    need(cases[CASE]["input"] == {"set": {"feedback_policy.feedback_text_policy": ""}}
         and cases[CASE]["expected"] == expected
         and rows[CASE] == dict(status="FAIL" if rejected else "PASS", actual=observed)
         and result["failed"] == ([CASE] if rejected else [])
         and result["counts"] == ({"PASS": 66, "FAIL": 1} if rejected else {"PASS": 67})
         and result["matched"] == sorted(original if rejected else cases)
         and (rc, result["status"]) == ((3, "FAIL") if rejected else (0, "PASS")),
         "WRONG_FAILURE_OR_UNEXPECTED_PASS")
    proof = dict(stage=stage, head=head, parent=parent, target=sha(candidate), reference=sha(good),
                 status=result["status"], rc=rc, registered=len(cases), executed=len(rows),
                 matched=len(result["matched"]), failed=result["failed"], actual=rows[CASE],
                 controls={k: rows[k]["status"] for k in (*CONTROLS, CONTROL, ISOLATION)},
                 rules=digest(cases), rows=digest(rows), old_rows=digest(prior),
                 ids=digest(sorted(cases)), definition=digest(cases[CASE]),
                 source="recipe" if stage == "register" else "stored",
                 new_case=cases[CASE] if stage == "register" else None)
    return proof


if __name__ == "__main__":
    stage = (ROOT / STAGE).read_text(encoding="utf-8").strip()
    head, parent = verify_host(stage)
    with runtime(ci=True) as tmp:
        proof = exercise(stage, head, parent, tmp)
    print("COUNCIL67 " + json.dumps(proof, sort_keys=True))
    if head:
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as out:
            print("stage=" + stage, file=out)
            print("exit_code=" + str(proof["rc"]), file=out)
            print("verdict=" + proof["status"], file=out)
            print("matched=" + str(proof["matched"]), file=out)
