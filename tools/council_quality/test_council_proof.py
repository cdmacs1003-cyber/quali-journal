"""Replay the Council proof job's own verdict against synthetic Actions job results."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import unittest

WORKFLOW = Path(__file__).resolve().parents[2] / ".github/workflows/council-proof.yml"


def control():
    results = {}
    for name, code, verdict in (("clean", "0", "PASS"), ("recurrence", "3", "FAIL"),
                                ("omission", "2", "HOLD"), ("removed", "2", "HOLD")):
        outputs = {"exit_code": code, "verdict": verdict,
                   "admitted": "true" if name == "clean" else ""}
        results[name] = {"result": "success", "outputs": outputs}
        results["deploy_" + name] = {"result": "success" if name == "clean" else "skipped"}
    return results


class CouncilProofTests(unittest.TestCase):
    def setUp(self):
        # Use the checked-in Python step, never a rule supplied by a finding or a shell.
        source = WORKFLOW.read_text(encoding="utf-8")
        self.assertEqual(source.count("\n  attest:\n"), 1)
        job = source.split("\n  attest:\n")[1]
        self.assertIn("    if: always()\n", job)
        self.assertIn("          RESULTS: ${{ toJSON(needs) }}\n", job)
        self.assertNotIn("continue-on-error", job)
        needs, = (line for line in job.splitlines() if line.startswith("    needs: ["))
        self.assertCountEqual(needs.split("[", 1)[1].removesuffix("]").split(", "), control())
        marker = "        run: |\n          python3 -I -B - <<'PY'\n"
        self.assertEqual(job.count(marker), 1)
        body = job.split(marker)[1].rstrip()
        self.assertTrue(body.endswith("\n          PY"))
        self.program = textwrap.dedent(body.removesuffix("\n          PY")).encode("utf-8")
        self.check_verdict(control(), None)

    def check_verdict(self, results, rejected_row):
        with tempfile.TemporaryDirectory() as name:
            summary = Path(name) / "summary.md"
            env = {k: os.environ[k] for k in ("SYSTEMROOT", "WINDIR") if k in os.environ}
            env.update(RESULTS=json.dumps(results), GITHUB_STEP_SUMMARY=str(summary))
            # Capture the expected error annotation. Only a broken assertion may fail CI.
            proc = subprocess.run([sys.executable, "-I", "-B", "-X", "utf8", "-"],
                                  cwd=name, env=env, input=self.program, capture_output=True,
                                  timeout=15)
            self.assertEqual(proc.returncode, 1 if rejected_row else 0, proc.stderr)
            self.assertEqual(proc.stderr, b"")
            report = summary.read_text(encoding="utf-8").splitlines()
        output = proc.stdout.decode("utf-8").splitlines()
        errors = [line for line in output if line.startswith("::error::")]
        self.assertEqual(output[len(errors):], report)
        self.assertEqual(sum("✅ 정상 통과" in line for line in report), 1)
        if rejected_row:
            self.assertEqual(len(errors), 1)
            self.assertIn("오류 재발", errors[0])
            self.assertIn("**❌ 확인 필요 · 오류 재발**", report)
            self.assertEqual([line for line in report if "❌ 시험 실패" in line], [rejected_row])
            self.assertEqual(sum("✅ 차단 확인" in line for line in report), 2)
        else:
            self.assertEqual(errors, [])
            self.assertIn("**✅ 4건 통과 · 정상 1건, 차단 3건**", report)
            self.assertEqual(sum("✅ 차단 확인" in line for line in report), 3)
            self.assertFalse(any("❌" in line for line in report))

    def test_council_missed_block(self):
        # A bad admission and an unexpected downstream execution each matter on their own.
        for admitted, ran in ((True, True), (True, False), (False, True)):
            with self.subTest(admitted=admitted, ran=ran):
                results = control()
                if admitted:
                    results["recurrence"]["outputs"]["admitted"] = "true"
                if ran:
                    results["deploy_recurrence"]["result"] = "success"
                observed = "실행" if ran else "건너뜀"
                self.check_verdict(results,
                                   f"| 오류 재발 | FAIL 3 | FAIL 3 | {observed} | ❌ 시험 실패 |")

        results = control()
        results["recurrence"]["outputs"] = dict(exit_code="0", verdict="PASS", admitted="true")
        results["deploy_recurrence"]["result"] = "success"
        self.check_verdict(results, "| 오류 재발 | FAIL 3 | PASS 0 | 실행 | ❌ 시험 실패 |")

    def test_council_missing_result(self):
        # A skipped downstream job cannot stand in for a verdict from the producer.
        for omitted in ("outputs", "empty", "verdict", "exit_code", "job"):
            with self.subTest(omitted=omitted):
                results = control()
                if omitted == "job":
                    del results["recurrence"]
                elif omitted == "empty":
                    results["recurrence"]["outputs"] = dict.fromkeys(("verdict", "exit_code", "admitted"), "")
                elif omitted == "outputs":
                    results["recurrence"]["outputs"] = {}
                else:
                    del results["recurrence"]["outputs"][omitted]
                self.check_verdict(results,
                                   "| 오류 재발 | FAIL 3 | 판정 누락 또는 불일치 | 건너뜀 | ❌ 시험 실패 |")


if __name__ == "__main__":
    unittest.main()
