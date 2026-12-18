"""Local, named test adapters. Council supplies data, never a program or a path."""
from copy import deepcopy
from pathlib import Path
import ast
import importlib.util
import re
import sys

from quality.challenges import PROBES, probe, wanted
from quality.files import child, digest, load, read, sha, valid_id, verify_files
from quality.gate import canonical
from quality.project import receipt_tests
from quality.simulation import SCENARIOS, trial
from quality.trace import probe_time

from runtime import HERE, ROOT, need, sqlite_fixture_path

F13 = "admin/f13_feedback_queue_contract.py"
FIXTURE = "admin/tests/test_f13_feedback_queue_contract.py"
REFERENCE = "tools/council_quality/receipt_reference.py"
PACKAGE = "tools/council_quality/checks.json"
TARGETS = {"feedback": [F13, FIXTURE], "receipt": [REFERENCE],
           "decision": [PACKAGE], "probe": [PACKAGE], "time": [PACKAGE]}
# Extensions are code-reviewed changes here, never imports requested by a finding.
CONTROL = "tools/council_quality/fixtures/f13_control.py"
EVIDENCE = {
    "EVIDENCE-control-isolation": "test_round_controls_ignore_candidate_fault",
    "EVIDENCE-council-missed-block": "test_council_missed_block",
    "EVIDENCE-council-missing-result": "test_council_missing_result",
    "EVIDENCE-long-path": "test_nested_receipt_can_be_written_and_cleaned",
    "EVIDENCE-ssot-git-error": "test_ssot_git_error",
    "EVIDENCE-ssot-manual": "test_ssot_manual",
    "EVIDENCE-ssot-omission": "test_ssot_omission",
    "EVIDENCE-ssot-partial": "test_ssot_partial",
    "EVIDENCE-ssot-pr": "test_ssot_pr",
    "EVIDENCE-ssot-workflow": "test_ssot_workflow",
    "EVIDENCE-unlinked": "test_unlinked_case_is_never_silently_ignored",
    "EVIDENCE-missing-repro": "test_changed_original_reproduction_cannot_be_green",
    "EVIDENCE-changed-answer": "test_changed_reply_cannot_close_an_open_finding",
}
TARGETS["integrity"] = ["tools/council_quality/" + n for n in
                        ("intake.py", "ledger.py", "engine.py", "adapters.py", "selftest.py")]

TARGETS["integrity"] += [CONTROL, ".github/workflows/council-proof.yml",
                         "tools/council_quality/test_council_proof.py",
                         ".github/workflows/ssot-check.yml",
                         "tools/council_quality/ssot_diff.py",
                         "tools/council_quality/test_ssot_diff.py"]


def subject(root, filename, name):
    """Compile only an explicit project file, directly from the measured bytes."""
    path = child(root, filename)
    mod = importlib.util.module_from_spec(importlib.util.spec_from_file_location(name, path))
    sys.modules[name] = mod
    exec(compile(read(path), str(path), "exec", dont_inherit=True), mod.__dict__)
    return mod


def initial_payload(root):
    tree = ast.parse(read(child(root, FIXTURE)))
    fn, = [node for node in tree.body if isinstance(node, ast.FunctionDef)
           and node.name == "_ready_payload"]
    need(len(fn.body) == 1 and isinstance(fn.body[0], ast.Return), "FIXTURE_NOT_LITERAL")
    payload = ast.literal_eval(fn.body[0].value)
    need(digest(payload) == "d3a39fc128d2b7be6aea7230f7939603e6895bbc9f8dc8dd935148130703ffce",
         "FEEDBACK_CONTROL_CHANGED")
    return payload


# Field and policy are independent of a reviewer-supplied expectation.
# A bounded probe is usable from a first answer even before a new case file exists.
POLICY = {
    "query": ("user_raw_query_stored", True, "USER_RAW_QUERY_STORAGE_BLOCK"),
    "answer": ("raw_answer_stored", True, "RAW_ANSWER_STORAGE_BLOCK"),
    "path": ("internal_path_allowed", True, "INTERNAL_PATH_BLOCK"),
    "surface": ("secret_surface_allowed", True, "SECRET_SURFACE_BLOCK"),
    "standard": ("paid_standard_raw_text_allowed", True, "PAID_STANDARD_RAW_TEXT_BLOCK"),
    "text": ("feedback_text_policy", "unknown", "FEEDBACK_TEXT_POLICY_SUMMARY_OR_POINTER_ONLY"),
    "promote": ("automation_may_promote_to_library", True, "AUTOMATION_LIBRARY_PROMOTION_BLOCK"),
    "human": ("human_review_required", False, "HUMAN_REVIEW"),
}
EDITS = ("missing", "null", "empty", "unsafe")


def automatic_case(adapter, key):
    if adapter != "feedback" or not key.startswith("F13-auto-"):
        return None
    _, _, name, edit = key.split("-")
    need(name in POLICY and edit in EDITS, "UNKNOWN_POLICY_PROBE")
    field, bad, rule = POLICY[name]
    path = "feedback_policy." + field
    if edit == "missing":
        patch = {"omit": [path]}
    else:
        patch = {"set": {path: {"null": None, "empty": "", "unsafe": bad}[edit]}}
    return dict(id=key, adapter=adapter, input=patch,
                expected=dict(status="HOLD", queue_ready=False, errors=["HOLD_" + rule + "_REQUIRED"]))


def altered(base, patch):
    """Allow small synthetic changes to known fields, not submitted executable content."""
    need(type(patch) is dict and set(patch) <= {"omit", "set"}, "PATCH_FORMAT")
    omit, replace = patch.get("omit", []), patch.get("set", {})
    need(type(omit) is list and type(replace) is dict and
         len(omit + list(replace)) == len(set(omit + list(replace))) <= 12, "PATCH_FIELDS")
    payload = deepcopy(base)
    for name in omit + list(replace):
        path = name.split(".")
        need(1 <= len(path) <= 2, "PATCH_PATH")
        container = payload if len(path) == 1 else payload[path[0]]
        field = path[-1]
        need(isinstance(container, dict) and field in container, "UNKNOWN_FIXTURE_FIELD")
        if name in omit:
            del container[field]
        else:
            value = replace[name]
            need(value is None or type(value) is bool or
                 (type(value) is int and -1 <= value <= 100) or
                 (type(value) is str and value in ("", " ", "HOLD", "ANSWERED", "REDACTED",
                     "INVALIDATED", "1", "unknown", "failure_record_candidate", "review_queue")) or
                 (type(value) in (dict, list) and not value), "UNSAFE_FIXTURE_VALUE")
            container[field] = value
    return payload


def plan():
    items = [dict(c, adapter="receipt") for c in receipt_tests()]
    for name, expected in SCENARIOS.items():
        items.append(dict(id="GATE-" + name, adapter="decision", input=name, expected=expected))
    for name in PROBES:
        items.append(dict(id="PROBE-" + name, adapter="probe", input=name, expected=wanted(name)))
    items += [dict(id="TRACE-finish", adapter="time", input="edit-finish", expected="REJECTED"),
              dict(id="TRACE-stable", adapter="time", input="unchanged", expected="REUSED")]
    items += load(HERE / "feedback.json")
    return items


def validate(c):
    need(type(c) is dict and set(c) == {"id", "adapter", "input", "expected"}
         and valid_id(c["id"]) and c["adapter"] in TARGETS and c["expected"] is not None
         and len(canonical(c)) <= 8192, "UNKNOWN_OR_INCOMPLETE_CASE")
    if c["adapter"] == "integrity":
        need(c["id"] in EVIDENCE and c["input"] == EVIDENCE[c["id"]]
             and c["expected"] == "PASS", "UNKNOWN_EVIDENCE_TEST")
    if c["adapter"] == "decision":
        need(c["input"] in SCENARIOS and c["expected"] in {"PASS", "FAIL", "HOLD"},
             "UNKNOWN_DECISION")
    if c["adapter"] == "time":
        need(c["input"] in ("unchanged", "edit-finish")
             and c["expected"] in ("REUSED", "REJECTED"), "UNKNOWN_TIME_CASE")
    if c["adapter"] == "feedback":
        e = c["expected"]
        need(type(e) is dict and set(e) == {"status", "queue_ready", "errors"}
             and e["status"] in ("READY", "HOLD", "INVALID")
             and e["queue_ready"] is (e["status"] == "READY")
             and type(e["errors"]) is list and bool(e["errors"]) != e["queue_ready"]
             and all(re.fullmatch(r"[A-Za-z0-9 _.-]{1,90}", s) for s in e["errors"]),
             "FEEDBACK_ORACLE")
        altered(initial_payload(ROOT), c["input"])
        automatic = automatic_case(c["adapter"], c["id"])
        need(not automatic or canonical(c) == canonical(automatic), "AUTOMATIC_CASE_CHANGED")


class Suite:
    def __init__(self, root=ROOT):
        self.root = root
        self.modules = {}
        self.base = None
        self.pins = self.measure()

    def measure(self):
        return {k: verify_files(self.root, paths) for k, paths in TARGETS.items()}

    def observe(self, case):
        kind, data = case["adapter"], deepcopy(case["input"])
        if kind == "feedback":
            if kind not in self.modules:
                self.modules[kind] = subject(self.root, F13, "_qlib_council_feedback")
                self.base = initial_payload(self.root)
            val = self.modules[kind].validate_feedback_queue_contract(altered(self.base, data))
            return {k: val[k] for k in ("status", "queue_ready", "errors")}
        if kind == "integrity":
            from selftest import evidence_check
            return evidence_check(data, self.root)
        if kind == "receipt":
            from quality import observer
            if kind not in self.modules:
                self.modules[kind] = subject(self.root, REFERENCE, "_qlib_receipt_reference")
            with sqlite_fixture_path(observer):
                return observer.run_case(self.modules[kind], data)
        if kind == "decision":
            return trial(data)
        if kind == "probe":
            return probe(data)
        if kind == "time":
            return probe_time(data)
        raise ValueError("ADAPTER_REQUIRED")

    def execute(self, cases):
        rows = {}
        for cid, case in cases.items():
            try:
                actual = self.observe(case)
                need(actual is not None, "NO_OBSERVATION")
                same = canonical(actual) == canonical(case["expected"])
                rows[cid] = dict(status="PASS" if same else "FAIL", actual=actual)
            except Exception as exc:
                rows[cid] = dict(status="HOLD", issue=type(exc).__name__)
        fresh = self.measure()
        for cid, case in cases.items():
            kind = case["adapter"]
            if self.pins[kind] != fresh[kind]:
                rows[cid] = dict(status="HOLD", issue="CHANGED_DURING_RUN")
        need(list(rows) == list(cases) and rows, "COVERAGE_LOST")
        return rows
