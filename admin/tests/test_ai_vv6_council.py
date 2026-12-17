"""Attach Council to the ordinary QLIB admin and VV6 discovery paths."""
from pathlib import Path
import json
import os
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]


class CouncilRegression(unittest.TestCase):
    def test_every_registered_case_on_the_current_checkout(self):
        flags = ["--ci"] if os.environ.get("GITHUB_ACTIONS") == "true" else []
        command = [sys.executable, "-I", "-B", "-X", "utf8", "tools/council_quality/run.py",
                   "check", "--json", *flags]
        result = subprocess.run(command, cwd=ROOT, timeout=120, capture_output=True)
        data = json.loads(result.stdout)
        missing = {cid: row.get("issue") for cid, row in data.get("rows", {}).items()
                   if row.get("status") == "HOLD"}
        self.assertEqual(result.returncode, 0, (data.get("failed"), missing,
                                               data.get("issues"), data.get("issue")))
        self.assertEqual(data["status"], "PASS")
        self.assertEqual(data["authorization"], "NOT_GRANTED")
        self.assertGreaterEqual(len(data["required"]), 57)
        self.assertGreaterEqual(len(data["integration_regressions"]), 4)
        self.assertTrue(set(data["integration_regressions"]) <= set(data["required"]))
        self.assertIn("F13-policy-replay", data["required"])
        self.assertEqual(len(data["imported_findings"]), 5)
        self.assertTrue(set(data["imported_findings"]) <= set(data["required"]))
        self.assertEqual(data["required"], data["executed"])
        self.assertEqual(data["required"], data["matched"])
        self.assertEqual(data["required"], sorted(data["rows"]))
        self.assertIn("F13-human", data["required"])
        self.assertIn("RCPT-ITEM", data["required"])
        self.assertFalse(data["unresolved"])
        self.assertFalse(data["failed"])


if __name__ == "__main__":
    unittest.main()
