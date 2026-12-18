"""Negative samples only for disposable GitHub-hosted pull request checkouts."""
from pathlib import Path
import argparse
import json
import os
import re

ROOT = Path(__file__).resolve().parents[2]


def inject(root, kind):
    """Change exactly one condition or case on disk. No Git, network or deployment calls."""
    if kind == "recurrence":
        path = root / "admin/f13_feedback_queue_contract.py"
        original = path.read_text(encoding="utf8")
        needle = '    if feedback_text_policy != "summary_or_pointer_only":'
        if original.count(needle) != 1:
            raise ValueError("unknown product version")
        # Round-trip evidence tests copy this file into their own clean controls.
        # Inject only in the primary checkout, never in those independent copies.
        fault = (f'    if feedback_text_policy == "unknown" and __file__ == {str(path)!r}:\n'
                 '        feedback_text_policy = "summary_or_pointer_only"\n')
        changed = original.replace(needle, fault + needle)
        expected = "F13-policy-replay"
    elif kind == "omission":
        path = root / "tools/council_quality/adapters.py"
        original = path.read_text(encoding="utf8")
        needle = "        for cid, case in cases.items():\n            try:"
        if original.count(needle) != 1:
            raise ValueError("unknown runner version")
        changed = original.replace(needle, '        for cid, case in cases.items():\n'
                                   '            if cid == "EVIDENCE-long-path":\n'
                                   '                continue\n            try:')
        expected = "EVIDENCE-long-path"
    elif kind == "removed":
        path = root / "tools/council_quality/checks.json"
        rows = json.loads(path.read_bytes())
        expected = "F13-policy-replay"
        rows.pop(expected)
        changed = json.dumps(rows, ensure_ascii=False)
    else:
        raise ValueError("bad case")
    if path.resolve() != path or not path.is_relative_to(root):
        raise ValueError("bad target")
    path.write_text(changed, encoding="utf8", newline="\n")
    print("Isolated test", kind, expected, path.relative_to(root).as_posix())


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("scenario", choices=["recurrence", "omission", "removed"])
    selected = arg.parse_args()
    if not (os.getenv("GITHUB_ACTIONS") == "true" and os.getenv("GITHUB_EVENT_NAME") == "pull_request"
            and os.getenv("GITHUB_BASE_REF") == "main"
            and re.fullmatch(r"refs/pull/[1-9][0-9]*/merge", os.getenv("GITHUB_REF", ""))
            and os.getenv("GITHUB_REPOSITORY") == "cdmacs1003-cyber/quali-journal"
            and os.getenv("PROOF_HOST") == "github-hosted"
            and Path(os.environ["GITHUB_WORKSPACE"]).resolve() == ROOT):
        raise SystemExit("requires a disposable GitHub-hosted PR checkout against main")
    inject(ROOT, selected.scenario)
