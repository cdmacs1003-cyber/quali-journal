"""Fail closed on incomplete Git comparisons. Never pass file names to the shell."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys


class Hold(Exception):
    pass


def require(condition, code):
    if not condition:
        raise Hold(code)


def git(*args):
    result = subprocess.run(
        ["git", "--no-optional-locks", "--no-replace-objects", *args],
        capture_output=True, timeout=60,
    )
    if result.returncode:
        print(f"git {args[0]} exited {result.returncode}", file=sys.stderr)
        raise Hold("GIT_" + args[0].upper().replace("-", "_") + "_FAILED")
    return result.stdout


def revision(ref):
    value = git("rev-parse", "--verify", ref).strip()
    require(re.fullmatch(rb"[a-f0-9]{40}", value), "INVALID_REVISION")
    return value.decode("ascii")


def revisions():
    head = revision("HEAD")
    require(head == os.getenv("GITHUB_SHA"), "WRONG_CHECKOUT")
    parent = revision("HEAD^1")
    event = os.getenv("GITHUB_EVENT_NAME")
    if event == "pull_request":
        # The checked-out PR merge commit must have the event base as parent one.
        require(parent == os.getenv("PR_BASE_SHA"), "PR_BASE_MISMATCH")
    else:
        require(event == "workflow_dispatch", "UNSUPPORTED_EVENT")
    return parent, head


def records(data):
    require(data and data.endswith(b"\0"), "EMPTY_OR_TRUNCATED_LIST")
    rows = data[:-1].split(b"\0")
    require(all(rows) and len(rows) == len(set(rows)), "INVALID_RECORDS")
    return rows


def tree(commit):
    entries = {}
    for row in records(git("ls-tree", "-rz", "--full-tree", commit)):
        mode_and_object, sep, path = row.partition(b"\t")
        require(sep and path and mode_and_object and path not in entries, "INVALID_TREE")
        entries[path] = mode_and_object
    return entries


def fingerprint(base, head, paths):
    # Paths are raw Git bytes. NUL is the only forbidden byte in a file name.
    require(paths, "EMPTY_COMPARISON")
    fields = [base.encode("ascii"), head.encode("ascii"), *sorted(paths)]
    return hashlib.sha256(b"\0".join(fields)).hexdigest()


def detect(base, head):
    paths = records(git("diff", "--no-ext-diff", "--no-textconv", "--no-renames",
                        "--ignore-submodules=none", "--name-only", "-z", base, head, "--"))
    print(f"SSOT comparison {base}..{head} selected {len(paths)} paths")
    return {"receipt": fingerprint(base, head, paths)}


def verify(base, head):
    require(os.getenv("DIFF_OUTCOME") == "success", "COMPARISON_NOT_SUCCESSFUL")
    receipt = os.getenv("DIFF_RECEIPT", "")
    require(re.fullmatch("[a-f0-9]{64}", receipt), "MISSING_OR_INVALID_RECEIPT")
    # Independently include additions, removals, mode changes and both sides of renames.
    before, after = tree(base), tree(head)
    paths = {p for p in before.keys() | after.keys() if before.get(p) != after.get(p)}
    require(receipt == fingerprint(base, head, paths), "CHANGED_FILES_MISMATCH")
    docs = any(re.search(rb"(?:SSOT_|Admin_DoD_).*\.md", p, re.S) for p in paths)
    deploy = b".github/workflows/ci-deploy-prod.yml" in paths
    print(f"SSOT verified {len(paths)} paths against both trees")
    for path in sorted(paths)[:50]:
        quoted = json.dumps(os.fsdecode(path), ensure_ascii=True)
        print("Path", quoted.replace("#", "\\u0023").replace(":", "\\u003a"))
    return {"docs": str(docs).lower(), "deploy": str(deploy).lower(), "verified": "true"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("detect", "verify"))
    step = parser.parse_args().step
    try:
        base, head = revisions()
        outputs = (detect if step == "detect" else verify)(base, head)
        require(revision("HEAD") == head, "CHECKOUT_CHANGED")
        with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="ascii") as stream:
            for key, value in outputs.items():
                print(f"{key}={value}", file=stream)
    except (Hold, OSError, KeyError, subprocess.SubprocessError) as exc:
        reason = str(exc) if isinstance(exc, Hold) else type(exc).__name__
        print(f"SSOT HOLD {reason}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
