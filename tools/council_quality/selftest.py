"""Isolated three-release experiment. All reviewer messages in this file are fictional."""
from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from runtime import runtime, HERE, ROOT
from test_council_proof import CouncilProofTests
from test_ssot_diff import SSOTTests

EXAMPLE = dict(id="F13-policy-replay", adapter="feedback",
               input={"set": {"feedback_policy.feedback_text_policy": "unknown"}},
               expected=dict(status="HOLD", queue_ready=False,
                             errors=["HOLD_FEEDBACK_TEXT_POLICY_SUMMARY_OR_POINTER_ONLY_REQUIRED"]))
EVENTS = []


# Immutable F13 reference from quali-journal d951498. Only the round-trip
# experiments use it. Suite's normal product checks still use the checkout.
CONTROL_SHA256 = "8691c7c022b6ed50ae51d761a8deb38318dc52533498da6862d845e7ce9bfb75"
GUARD = b'if feedback_text_policy != "summary_or_pointer_only":'


def reference_contract(checkout):
    from adapters import CONTROL
    from quality.files import child, sha
    from runtime import need
    data = read(child(checkout, CONTROL)).replace(b"\r\n", b"\n")
    need(sha(data) == CONTROL_SHA256 and data.count(GUARD) == 1, "F13_CONTROL_CHANGED")
    return data


def copy_subjects(checkout, destination, product):
    for filename in {n for names in TARGETS.values() for n in names}:
        dest = destination / filename
        dest.parent.mkdir(parents=True, exist_ok=True)
        write_new(dest, product if filename == F13 else read(checkout / filename))


class ControlIsolationTests(unittest.TestCase):
    checkout = ROOT

    def test_round_controls_ignore_candidate_fault(self):
        """The empty-string defect belongs to the candidate, never its controls."""
        from adapters import EVIDENCE, automatic_case
        clean = reference_contract(self.checkout)
        changed = clean.replace(GUARD, b'if feedback_text_policy not in ("summary_or_pointer_only", ""):')
        cid = "F13-auto-text-empty"
        normal = next(c for c in plan() if c["id"] == "F13-normal")
        empty = automatic_case("feedback", cid)
        probes = {normal["id"]: normal, cid: empty}
        controls = ("EVIDENCE-changed-answer", "EVIDENCE-long-path",
                    "EVIDENCE-missing-repro", "EVIDENCE-unlinked")
        ready = dict(status="READY", queue_ready=True, errors=[])
        blocked = dict(status="HOLD", queue_ready=False,
                       errors=["HOLD_FEEDBACK_TEXT_POLICY_SUMMARY_OR_POINTER_ONLY_REQUIRED"])
        with tempfile.TemporaryDirectory(dir=TEMP) as name:
            target = Path(name)
            copy_subjects(self.checkout, target, clean)
            good = Suite(target).execute(probes)
            self.assertEqual(good[cid], dict(status="PASS", actual=blocked))
            self.assertEqual(good["F13-normal"], dict(status="PASS", actual=ready))

            (target / F13).write_bytes(changed)
            for key in controls:
                probes[key] = dict(adapter="integrity", id=key, input=EVIDENCE[key], expected="PASS")
            rows = Suite(target).execute(probes)
            self.assertEqual(set(rows), set(probes))
            self.assertEqual(rows[cid], dict(status="FAIL", actual=ready))
            self.assertEqual(rows["F13-normal"], good["F13-normal"])
            for key in controls:
                with self.subTest(control=key):
                    self.assertEqual(rows[key], dict(status="PASS", actual="PASS"))
            self.assertEqual(read(target / F13), changed)
            self.assertEqual(reference_contract(target), clean)


class RoundTests(unittest.TestCase):
    checkout = ROOT

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(dir=TEMP)))
        self.work = self.root / "work"
        self.work.mkdir()
        self.bank = self.root / "ledger"
        self.bank.mkdir()
        for name in ("000001.json", "HEAD.json"):
            data = GENESIS if name.startswith("0") else dict(n=1, tip=digest(GENESIS))
            write_json(self.bank / name, data)
        self.good = reference_contract(self.checkout)
        copy_subjects(self.checkout, self.root, self.good)
        self.product = self.root / F13
        self.bad = self.good.replace(GUARD, b'if False:  # synthetic omission')
        self.product.write_bytes(self.bad)
        self.run_dir = begin(self.registry(), Suite(self.root), "feedback", "synthetic-v1",
                             simulated=True)
        self.fixture = self.run_dir / "cases.json"

    def define(self, *cases):
        write_json(self.fixture, list(cases))

    def registry(self):
        return Registry(self.bank, self.work)

    def reply(self, seat="claude", ids=None, verdict="CONCERN"):
        fake_round(self.run_dir, seat, "clean")
        folder = self.run_dir / "reviews" / seat
        answer = dict(seal=self.run_dir.name, reason="Synthetic test only", verdict=verdict)
        if verdict == "CONCERN":
            answer["case_ids"] = [EXAMPLE["id"]] if ids is None else ids
            if EXAMPLE["id"] in answer["case_ids"] and not self.fixture.exists():
                self.define(EXAMPLE)
        line = json.dumps(answer)
        (folder / "r1-answer.md").write_text(line, encoding="utf-8")
        f = folder / "r1-events.jsonl"
        events = [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines()]
        if seat == "claude":
            events[0]["result"] = line
        else:
            events[0]["item"]["text"] = line
        f.write_text("\n".join(map(json.dumps, events)), encoding="utf-8")

    def check(self, sync=True):
        return evaluate(self.registry(), Suite(self.root), simulated=True, sync=sync)

    def test_three_versions_and_two_witnesses(self):
        self.reply("codex")
        self.reply("claude")
        r1, a1 = self.check()
        self.assertEqual(r1["status"], "FAIL")
        self.assertEqual(r1["failed"], [EXAMPLE["id"]])
        self.assertEqual(a1.count("red"), 1)
        self.assertEqual(r1["cumulative_review_receipts"], 2)
        self.assertEqual(r1["unique_registered"], 1)
        # V2 and V3 declare NO new case, plan or review. Run only the ordinary gate.
        self.product.write_bytes(self.good)
        r2, a2 = self.check()
        self.assertEqual((r2["status"], a2), ("PASS", ["green"]))
        self.assertEqual(r2["fixed"], 1)
        readback, changes = self.check()
        self.assertEqual((readback, changes), (r2, []))
        self.product.write_bytes(self.bad + b"\n# next edition\n")
        r3, a3 = self.check(False)
        self.assertEqual((r3["status"], r3["failed"], a3), ("FAIL", [EXAMPLE["id"]], []))
        self.assertEqual(r3["required"], r3["executed"])
        self.assertEqual(r3["required"], r2["required"])
        self.assertEqual(r3["required"], r1["required"])
        for result in (r1, r2, r3):
            EVENTS.append(dict(scope="SYNTHETIC_MUTATION_ONLY", status=result["status"],
                required=len(result["required"]), executed=len(result["executed"]),
                failed=result["failed"], observed=result["rows"][EXAMPLE["id"]],
                control=result["rows"]["F13-normal"], ledger=result["ledger"],
                target=result["subjects"]["feedback"][F13], external_calls=0))

    def test_missing_reviewer_cannot_mask_confirmed_error(self):
        self.reply()
        result, _ = self.check()
        self.assertEqual(result["status"], "FAIL")
        self.assertTrue(any("codex:MISSING" in x for x in result["issues"]))
        self.assertEqual(result["red"], 1)

    def test_new_unknown_case_blocks_without_product_execution_by_ai(self):
        self.reply("codex", verdict="CLEAR")
        self.reply(ids=["not-yet-reproduced"])
        result, _ = self.check()
        self.assertEqual(result["status"], "HOLD")
        self.assertEqual(result["unresolved"][0][1], "not-yet-reproduced")
        self.assertEqual(result["red"], 0)

    def test_changed_target_cannot_qualify_stale_claim(self):
        self.reply("codex", verdict="CLEAR")
        self.reply()
        self.product.write_bytes(self.good)
        result, _ = self.check()
        self.assertEqual(result["status"], "HOLD")
        self.assertTrue(any("STALE_DISCOVERY" in s for s in result["issues"]))
        self.assertEqual(result["red"], 0)

    def test_unconfirmed_case_is_not_a_defect(self):
        self.reply("codex", verdict="CLEAR")
        self.reply(ids=["F13-trace"])
        result, _ = self.check()
        self.assertEqual((result["status"], result["red"]), ("HOLD", 0))

    def test_first_reply_generates_a_case_without_an_operator_file(self):
        cid = "F13-auto-text-empty"
        self.reply("codex", verdict="CLEAR")
        self.reply(ids=[cid])
        self.assertFalse(self.fixture.exists())
        first, updates = self.check()
        self.assertEqual((first["failed"], updates.count("red")), ([cid], 1))
        self.product.write_bytes(self.good)
        second, _ = self.check()
        self.assertEqual((second["status"], second["fixed"]), ("PASS", 1))
        self.product.write_bytes(self.bad + b"# next")
        third, _ = self.check(False)
        self.assertEqual((third["failed"], third["required"]), ([cid], first["required"]))
        self.assertFalse(self.fixture.exists())

    def test_named_policy_inputs_are_distinct_and_check_the_real_contract(self):
        from adapters import POLICY, EDITS, automatic_case
        cases = {}
        for field in POLICY:
            for edit in EDITS:
                cid = f"F13-auto-{field}-{edit}"
                cases[cid] = automatic_case("feedback", cid)
                validate(cases[cid])
        outcomes = Suite(ROOT).execute(cases)
        self.assertEqual(len(outcomes), 32)
        self.assertEqual([k for k, r in outcomes.items() if r["status"] != "PASS"], [])

    def test_two_ids_for_one_failure_share_one_registered_test(self):
        self.reply("codex", ids=["F13-auto-text-unsafe"])
        self.reply()
        result, _ = self.check()
        self.assertEqual((result["red"], result["unique_registered"]), (2, 1))
        self.product.write_bytes(self.good)
        second, _ = self.check()
        self.assertEqual((second["status"], second["fixed"]), ("PASS", 2))
        self.assertEqual(len(second["required"]), len(plan()) + 1)

    def test_unlinked_case_is_never_silently_ignored(self):
        self.reply("codex", verdict="CLEAR")
        self.reply(verdict="CLEAR")
        self.define(EXAMPLE)
        result, _ = self.check()
        self.assertEqual(result["status"], "HOLD")
        self.assertTrue(any("UNLINKED_CASE" in i for i in result["issues"]))

    def test_changed_original_reproduction_cannot_be_green(self):
        self.reply("codex", verdict="CLEAR")
        self.reply()
        self.assertEqual(self.check()[0]["status"], "FAIL")
        self.product.write_bytes(self.good)
        self.fixture.write_text("[]", encoding="utf-8")
        result, changes = self.check()
        self.assertEqual(result["status"], "HOLD")
        self.assertNotIn("green", changes)
        self.assertIn(EXAMPLE["id"], result["matched"])
        self.assertTrue(any("REPRODUCTION_CHANGED" in i for i in result["issues"]))

    def test_changed_reply_cannot_close_an_open_finding(self):
        self.reply("codex", verdict="CLEAR")
        self.reply()
        self.assertEqual(self.check()[0]["status"], "FAIL")
        self.product.write_bytes(self.good)
        (self.run_dir / "reviews/claude/r1-answer.md").write_text("{}", encoding="utf-8")
        result, changes = self.check()
        self.assertEqual(result["status"], "HOLD")
        self.assertNotIn("green", changes)
        self.assertEqual(result["fixed"], 0)

    def test_changed_reply_retains_old_record(self):
        self.reply("codex", verdict="CLEAR")
        self.reply(verdict="CLEAR")
        result, _ = self.check()
        self.assertEqual(result["status"], "PASS")
        folder = self.run_dir / "reviews" / "claude"
        (folder / "r1-answer.md").write_text("{}", encoding="utf-8")
        result2, changes = self.check()
        self.assertEqual((result2["status"], changes), ("HOLD", []))
        self.assertEqual(result2["ledger"], result["ledger"])

    def test_deleted_ledger_entry(self):
        (self.bank / "000002.json").rename(self.root / "hidden.json")
        with self.assertRaisesRegex(ValueError, "INCOMPLETE_HISTORY"):
            self.registry()

    def test_truncated_tail_and_replaced_head(self):
        (self.bank / "000002.json").rename(self.root / "hidden.json")
        (self.bank / "HEAD.json").write_text(json.dumps(dict(n=1, tip=digest(GENESIS))), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "REGISTRY_ROLLBACK"):
            self.registry()

    def test_altered_number_and_equal_count(self):
        original = plan()
        original[0]["id"] = "unexpected-change"
        with patch("ledger.plan", return_value=original), self.assertRaisesRegex(ValueError, "BASELINE"):
            self.registry()

    def test_control_must_be_green(self):
        self.reply()
        self.product.write_bytes(self.bad)
        reg, suite = self.registry(), Suite(self.root)
        rows = {EXAMPLE["id"]: dict(status="FAIL", actual={"status":"READY"}),
                "F13-normal": dict(status="FAIL", actual={"status":"HOLD"})}
        changes, issues = [], []
        all_cases, current = collect(reg, suite, True, issues, changes, simulated=True)
        settle(reg, suite, rows, all_cases, current, changes, issues)
        self.assertFalse(reg.red)
        self.assertTrue(reg.pending)

    def test_nested_receipt_can_be_written_and_cleaned(self):
        from runtime import scratch_path
        with tempfile.TemporaryDirectory(dir=scratch_path(self.root)) as nested:
            root = Path(nested)
            receipt = root / ("v" * 85) / ("r" * 85) / ("a" * 64) / "reviews/claude/r1-events.jsonl"
            self.assertGreater(len(str(receipt)), 260)
            receipt.parent.mkdir(parents=True)
            write_new(receipt, b"synthetic")
            self.assertEqual(read(receipt), b"synthetic")
        self.assertFalse(root.exists())

    def test_automatic_execution_of_unknown_code_is_not_allowed(self):
        with self.assertRaisesRegex(ValueError, "UNKNOWN_OR_INCOMPLETE_CASE"):
            validate(dict(EXAMPLE, adapter="python"))
        with self.assertRaisesRegex(ValueError, "PATCH_FORMAT"):
            validate(dict(EXAMPLE, input={"cmd": "not-an-adapter"}))


def configure(temp):
    global TEMP, TARGETS, F13, Suite, plan, validate, evaluate, begin, collect, settle
    global Registry, GENESIS, digest, read, write_json, write_new, fake_round
    TEMP = temp
    from adapters import TARGETS, F13, Suite, plan, validate
    from engine import evaluate
    from intake import begin, collect, settle
    from ledger import Registry, GENESIS
    from quality.files import digest, read, write_json, write_new
    from quality.simulation import fake_round


def evidence_check(name, checkout=ROOT):
    # Isolated genesis fixtures never load production journal extensions.
    from quality.observer import LAB
    from adapters import EVIDENCE
    configure(LAB / "tmp")
    if name not in EVIDENCE.values():
        raise ValueError("UNKNOWN_EVIDENCE_CASE")
    if name == "test_round_controls_ignore_candidate_fault":
        suite = ControlIsolationTests
    elif name.startswith("test_council_"):
        suite = CouncilProofTests
    elif name.startswith("test_ssot_"):
        suite = SSOTTests
    else:
        suite = RoundTests
    test = suite(name)
    if isinstance(test, (RoundTests, ControlIsolationTests)):
        test.checkout = checkout
    report = test.run()
    if report.testsRun != 1 or report.skipped or report.errors or report.expectedFailures:
        raise ValueError("INCOMPLETE_EVIDENCE_TEST")
    return "PASS" if report.wasSuccessful() else "FAIL"


if __name__ == "__main__":
    with runtime(ci="--ci" in sys.argv) as temp:
        configure(temp)
        outcome = unittest.main(argv=[sys.argv[0], "-v"], exit=False)
        print(json.dumps(EVENTS))
        sys.exit(0 if outcome.result.wasSuccessful() else 1)
