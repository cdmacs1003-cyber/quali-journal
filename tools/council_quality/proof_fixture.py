"""Negative samples only for disposable Actions checkouts of the CI proof branch."""
from pathlib import Path
import argparse
import json
import os

ROOT = Path(__file__).resolve().parents[2]
BRANCH = "refs/heads/ci/council-regression-20261218"


def inject(root, kind):
    """Change exactly one condition or case on disk. No Git, network or deployment calls."""
    if kind == "recurrence":
        path = root / "admin/f13_feedback_queue_contract.py"
        original = path.read_text(encoding="utf8")
        needle = '    if feedback_text_policy != "summary_or_pointer_only":'
        if original.count(needle) != 1:
            raise ValueError("unknown product version")
        changed = original.replace(needle, '    if feedback_text_policy == "unknown":\n'
                                   '        feedback_text_policy = "summary_or_pointer_only"\n' + needle)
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
    if not (os.getenv("GITHUB_ACTIONS") == "true" and os.getenv("GITHUB_REF") == BRANCH
            and os.getenv("GITHUB_EVENT_NAME") == "push"
            and os.getenv("GITHUB_REPOSITORY") == "cdmacs1003-cyber/quali-journal"
            and os.getenv("PROOF_HOST") == "github-hosted"
            and Path(os.environ["GITHUB_WORKSPACE"]).resolve() == ROOT):
        raise SystemExit("requires the dedicated GitHub-hosted proof checkout")
    inject(ROOT, selected.scenario)
