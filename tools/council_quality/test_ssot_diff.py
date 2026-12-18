"""Exercise the real comparison CLI offline. All commits and outputs are disposable."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
WORKFLOW = HERE.parents[1] / ".github/workflows/ssot-check.yml"
CLI = HERE / "ssot_diff.py"


class SSOTTests(unittest.TestCase):
    def repo(self, protected=False):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.env = {k: v for k, v in os.environ.items()
                    if not k.startswith(("GIT_", "GH_", "GITHUB_", "ACTIONS_"))}
        self.env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull,
                        GIT_TERMINAL_PROMPT="0", GITHUB_EVENT_NAME="workflow_dispatch",
                        GIT_AUTHOR_NAME="Test", GIT_COMMITTER_NAME="Test",
                        GIT_AUTHOR_EMAIL="test@example.invalid", GIT_COMMITTER_EMAIL="test@example.invalid")
        self.git("init", "-q", "--initial-branch=fixture")
        (self.root / "base").write_bytes(b"baseline\n")
        doc = self.root / "SSOT_old.md"
        if protected:
            doc.write_bytes(b"document\n")
        self.base = self.commit()
        if protected:
            doc.rename(self.root / "renamed.md")
            deploy = self.root / ".github/workflows/ci-deploy-prod.yml"
            deploy.parent.mkdir(parents=True)
            deploy.write_bytes(b"# fixture\n")
            if os.name != "nt":
                (self.root / "newline\nverified=false").write_bytes(b"untrusted\n")
        (self.root / "cloudbuild.yaml").write_bytes(b"# verification\n")
        self.head = self.commit()
        self.env["GITHUB_SHA"] = self.head

    def git(self, *args):
        return subprocess.check_output(["git", *args], cwd=self.root, env=self.env,
                                       timeout=15, stderr=subprocess.PIPE).decode().strip()

    def commit(self):
        self.git("add", "--all")
        self.git("commit", "-qm", "fixture")
        return self.git("rev-parse", "HEAD")

    def step(self, step, failure=None, **extra):
        output = self.root / ".git" / ("output-" + step)
        output.write_bytes(b"")
        env = dict(self.env, GITHUB_OUTPUT=str(output), **extra)
        proc = subprocess.run([sys.executable, "-I", "-B", str(CLI), step],
                              cwd=self.root, env=env, capture_output=True, timeout=30)
        self.assertEqual(proc.returncode, 2 if failure else 0, proc.stderr)
        if failure:
            self.assertIn(("SSOT HOLD " + failure).encode(), proc.stderr)
            self.assertEqual(output.read_bytes(), b"")
            if __name__ == "__main__":
                print(f"{step} {failure} exit 2, no admission output", flush=True)
            return
        rows = output.read_text(encoding="ascii").splitlines()
        result = dict(row.split("=", 1) for row in rows)
        self.assertEqual(len(result), len(rows))
        return result

    def test_ssot_manual(self):
        self.repo()  # No remote and no PR base ref, just like a manual checkout.
        proof = self.step("detect")
        expected = hashlib.sha256(b"\0".join([self.base.encode(), self.head.encode(),
                                              b"cloudbuild.yaml"])).hexdigest()
        self.assertEqual(proof, {"receipt": expected})
        flags = self.step("verify", DIFF_OUTCOME="success", DIFF_RECEIPT=expected)
        self.assertEqual(flags, {"verified": "true", "docs": "false", "deploy": "false"})
        self.step("detect", "WRONG_CHECKOUT", GITHUB_SHA=self.base)
        self.git("checkout", "-q", "--detach", self.base)
        self.step("detect", "GIT_REV_PARSE_FAILED", GITHUB_SHA=self.base)

    def test_ssot_pr(self):
        self.repo(protected=True)
        self.env.update(GITHUB_EVENT_NAME="pull_request", PR_BASE_SHA=self.base)
        proof = self.step("detect")
        flags = self.step("verify", DIFF_OUTCOME="success", DIFF_RECEIPT=proof["receipt"])
        self.assertEqual(flags, {"verified": "true", "docs": "true", "deploy": "true"})
        self.env["PR_BASE_SHA"] = self.head
        self.step("detect", "PR_BASE_MISMATCH")
        del self.env["PR_BASE_SHA"]
        self.step("detect", "PR_BASE_MISMATCH")

    def test_ssot_git_error(self):
        self.repo()
        # A real Git failure with valid, available commits. No mocked subprocess.
        self.git("config", "diff.orderFile", "missing-order-file")
        self.step("detect", "GIT_DIFF_FAILED")

    def test_ssot_omission(self):
        self.repo()
        self.step("verify", "COMPARISON_NOT_SUCCESSFUL", DIFF_OUTCOME="skipped")
        self.step("verify", "MISSING_OR_INVALID_RECEIPT", DIFF_OUTCOME="success")
        self.step("verify", "MISSING_OR_INVALID_RECEIPT", DIFF_OUTCOME="success", DIFF_RECEIPT="abc")
        self.git("commit", "--allow-empty", "-qm", "empty")
        self.step("detect", "EMPTY_OR_TRUNCATED_LIST", GITHUB_SHA=self.git("rev-parse", "HEAD"))

    def test_ssot_partial(self):
        self.repo(protected=True)
        partial = hashlib.sha256(b"\0".join([self.base.encode(), self.head.encode(),
                                             b"cloudbuild.yaml"])).hexdigest()
        self.step("verify", "CHANGED_FILES_MISMATCH", DIFF_OUTCOME="success", DIFF_RECEIPT=partial)

    def test_ssot_workflow(self):
        source = WORKFLOW.read_text(encoding="utf8")
        self.assertNotIn("github.base_ref", source)
        self.assertNotIn("|| true", source)
        for step in ("detect", "verify"):
            cmd = "        run: python3 -I -B tools/council_quality/ssot_diff.py " + step
            self.assertEqual(source.splitlines().count(cmd), 1)
        for required in ("github.event.pull_request.base.sha", "steps.changes.outputs.receipt",
                         "steps.verified.outputs.verified == 'true'", "steps.verified.outputs.docs",
                         "steps.verified.outputs.deploy", "if: always()", "test_ssot_diff.py -v"):
            self.assertIn(required, source)
        for key in ("changes", "verified", "docs", "deploy", "replay"):
            self.assertIn(f"steps.{key}.outcome == 'success'", source)


if __name__ == "__main__":
    unittest.main()
