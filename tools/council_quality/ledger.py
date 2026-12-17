"""Append-only QLIB review and regression history. A compact head is verified, never trusted alone."""
from pathlib import Path
import os
import re
import subprocess

from quality.files import digest, load, loads, now, plain, read, sha, valid_id, write_json
from quality.gate import canonical, SEATS
from adapters import TARGETS, plan, validate
from runtime import HERE, ROOT, need

BASE = "f86044a154b0b16785c5480e4e253375ee96862b327c2bce92ccdbaf9e4ab283"
GENESIS = {"n": 1, "previous": None, "format": 1, "baseline": BASE}
CHECKS = HERE / "checks.json"
RULES = "fc36e1c3d5e79de21bea9e4d3763926e5f932173adc4779e402cf8a20c313b69"
HEX = re.compile("[0-9a-f]{64}")


def is_hash(v):
    return type(v) is str and HEX.fullmatch(v)


def primary(pins, adapter):
    return pins[TARGETS[adapter][0]]


def same(a, b):
    return canonical(a) == canonical(b)


def identity(c):
    return digest([c["adapter"], c["input"], c["expected"]])


def insert(cases, case):
    validate(case)
    key = case["id"]
    need(key not in cases or same(cases[key], case), "CHANGED_REGISTERED_TEST")
    need(key in cases or key.lower() not in {k.lower() for k in cases}, "CASE_ID_COLLISION")
    cases[key] = case


class Registry:
    def __init__(self, folder=CHECKS, work=None):
        self.folder, self.work = folder, work
        self.cases, self.opens, self.replies, self.red, self.fixed = {}, {}, {}, {}, {}
        self.pending = set()
        self.guards = {}
        self.integration = {}
        self.reconciled = set()
        self.chain = []
        self.reload()

    def reload(self):
        base = plan()
        need(digest(base) == BASE, "BASELINE_CHECKS_CHANGED")
        for c in base:
            insert(self.cases, c)
        self.imported = ["RCPT-ITEM", "RCPT-EDITION", "GATE-changed-measurement",
                         "GATE-truncated-answer", "TRACE-finish"]
        if self.folder == CHECKS:
            # This read-only distribution has no work history or reviewer responses.
            rows = load(CHECKS)
            need(digest(rows) == RULES, "INCOMPLETE_CHECKS")
            for cid, case in rows.items():
                need(case["id"] == cid, "WRONG_ID")
                insert(self.cases, case)
            need(same(self.cases, rows), "INCOMPLETE_CHECKS")
            self.integration = {k:c for k,c in rows.items() if c["adapter"] == "integrity"}
            self.guards = {"F13-policy-replay": rows["F13-policy-replay"]}
            self.chain.append(digest(rows))
            return
        # Only isolated self-tests create journals in temporary directories.
        plain(self.folder)
        head = load(self.folder / "HEAD.json")
        n = head["n"]
        need(type(n) is int and 1 <= n <= 999999, "BAD_HEAD")
        expected = {f"{i:06d}.json" for i in range(1, n + 1)} | {"HEAD.json"}
        need(expected == {p.name for p in self.folder.iterdir()}, "INCOMPLETE_HISTORY")
        previous = None
        for i in range(1, n + 1):
            event = load(self.folder / f"{i:06d}.json")
            need(type(event["n"]) is int and event["n"] == i and event["previous"] == previous,
                 "BROKEN_HISTORY")
            if i == 1:
                need(same(event, GENESIS), "GENESIS_CHANGED")
            else:
                need(set(event) == {"n", "previous", "at", "changes"} and event["changes"],
                     "BAD_EVENT")
                for action in event["changes"]:
                    self.apply(action)
            previous = digest(event)
            self.chain.append(previous)
        need(same(self.head(), head) and same(head, load(self.folder / "HEAD.json")), "HEAD_CHANGED")
        if self.work:
            pins = self.work / "committed"
            if pins.exists():
                plain(pins)
                for ref in pins.iterdir():
                    old = load(ref)
                    need(ref.name == f"{old['n']:06d}.json", "BAD_LOCAL_ANCHOR")
                    self.contains(old)
            need(n == 1 or (pins / f"{n:06d}.json").is_file(),
                 "LOCAL_ANCHOR_MISSING")

    def contains(self, other):
        n = other["n"]
        need(type(n) is int and 1 <= n <= len(self.chain)
             and self.chain[n-1] == other["tip"], "REGISTRY_ROLLBACK")

    def compare_git(self, base):
        """Compare against the event's actual parent or merge base, including removed entries."""
        need(re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", base), "BASE_COMMIT_REQUIRED")
        def git(*args):
            p = subprocess.run(["git", "--no-optional-locks", *args], cwd=ROOT,
                               capture_output=True, timeout=20)
            need(p.returncode == 0, "BASE_UNAVAILABLE")
            return p.stdout
        path = "tools/council_quality/checks.json"
        if git("ls-tree", "--name-only", base, "--", path).strip():
            previous = loads(git("show", base + ":" + path))
            need(all(k in self.cases and same(self.cases[k], old)
                     for k, old in previous.items()), "REGISTRY_ROLLBACK")
        else:
            need(not git("ls-tree", "--name-only", base, "--", "tools/council_quality/run.py").strip(),
                 "BASE_MISSING_LEDGER")

    def head(self):
        return {"n": len(self.chain), "tip": self.chain[-1]}

    def apply(self, action):
        kind, run = action["kind"], action["run"]
        need(is_hash(run), "INVALID_SEAL")
        if kind == "open":
            need(run not in self.opens and action["adapter"] in TARGETS
                 and is_hash(action["target"]) and is_hash(action["contract"]), "BAD_OPEN")
            self.opens[run] = action
            return
        opening = self.opens[run]
        if kind == "review":
            seat, ids, verdict = action["seat"], action["ids"], action["verdict"]
            need(seat in SEATS and (run, seat) not in self.replies and is_hash(action["receipt"])
                 and verdict in ("CLEAR", "HOLD", "CONCERN") and type(ids) is list
                 and len(ids) == len(set(ids)) and all(map(valid_id, ids))
                 and (not ids or verdict == "CONCERN"), "BAD_REVIEW")
            self.replies[run, seat] = action
            if verdict == "CONCERN":
                self.pending.update((run, cid) for cid in ids if (run, cid) not in self.red)
            return
        if kind == "reconciled":
            need(run not in self.reconciled and self.complete(run) and
                 action["receipts"] == self.receipts(run), "INCOMPLETE_RECEIPTS")
            self.reconciled.add(run)
            return
        key = run, action["finding"]
        if kind == "red":
            need(key in self.pending and key not in self.red, "UNLINKED_RED")
            c, control = action["case"], self.cases[action["control"]]
            need(c["adapter"] == control["adapter"] == opening["adapter"]
                 and (c["id"] == key[1] or (c["id"] in self.cases and same(c, self.cases[c["id"]])))
                 and not same(c["input"], control["input"])
                 and same(action["normal"], control["expected"])
                 and action["observed"] is not None and not same(action["observed"], c["expected"]),
                 "RED_OR_CONTROL_INVALID")
            need(action["source"] in ("case_file", "registry", "recipe")
                 and action["definition"] == digest(dict(c, id=key[1])), "BAD_DEFINITION_LINK")
            insert(self.cases, c)
            self.red[key] = action
            self.pending.remove(key)
            return
        need(kind == "green" and key in self.red and key not in self.fixed
             and run in self.reconciled, "UNLINKED_GREEN")
        red = self.red[key]
        need(is_hash(action["target"]) and action["target"] != opening["target"]
             and same(action["observed"], red["case"]["expected"])
             and same(action["normal"], red["normal"]), "GREEN_OR_CONTROL_INVALID")
        self.fixed[key] = action

    def complete(self, run):
        replies = [self.replies.get((run, seat)) for seat in SEATS]
        return all(row and (row["verdict"] == "CLEAR" or
                   (row["verdict"] == "CONCERN" and row["ids"])) for row in replies
                   ) and not any(r == run for r, _ in self.pending)

    def receipts(self, run):
        return digest([self.replies[run, seat] for seat in SEATS])

    def issues(self):
        blocked = []
        for run in self.opens:
            if run not in self.reconciled:
                blocked.append(run + ":RECONCILIATION_REQUIRED")
            for seat in SEATS:
                row = self.replies.get((run, seat))
                if not row:
                    blocked.append(run + ":" + seat + ":MISSING_REVIEW")
                elif row["verdict"] == "HOLD" or (row["verdict"] == "CONCERN" and not row["ids"]):
                    blocked.append(run + ":" + seat + ":REVIEW_NEEDS_EVIDENCE")
        blocked += [r + ":" + c + ":NEEDS_REPRODUCTION" for r, c in sorted(self.pending)]
        blocked += [r + ":" + c + ":NEEDS_VERIFIED_FIX" for r, c in self.red if (r, c) not in self.fixed]
        return blocked

    def commit(self, changes):
        """Caller validated each change on this object. Never retry an interrupted append."""
        if not changes:
            return self
        need(self.work is not None, "READ_ONLY_REGISTRY")
        need(load(self.folder / "HEAD.json") == self.head(), "CONCURRENT_WRITE")
        n = len(self.chain) + 1
        event = dict(n=n, previous=self.chain[-1], at=now(), changes=changes)
        tip = dict(n=n, tip=digest(event))
        pins = self.work / "committed"
        pins.mkdir(exist_ok=True)
        plain(pins)
        write_json(self.folder / f"{n:06d}.json", event)
        write_json(pins / f"{n:06d}.json", tip)
        write_json(self.folder / "HEAD.next", tip)
        os.replace(self.folder / "HEAD.next", self.folder / "HEAD.json")
        saved = Registry(self.folder, self.work)
        need(saved.head() == tip, "APPEND_READBACK")
        return saved
