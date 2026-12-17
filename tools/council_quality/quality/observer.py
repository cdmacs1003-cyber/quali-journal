"""Run the historical pure reducers against disposable data, never a live store."""
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

from .files import child, read, require, sha
from .gate import canonical, text

LAB = Path(__file__).resolve().parents[1]


def valid_row(row):
    return (type(row) is list and len(row) == 5 and type(row[2]) is int
            and 0 < row[2] < 2**63 and all(
                text(row[i]) and len(row[i]) <= 256 and all(c.isprintable() for c in row[i])
                for i in (0, 1, 3, 4)) and row[1].strip() == row[1])


def identities(rows):
    """Independent oracle from the ordered-edition requirement in work/README.md."""
    known, last, keep = {}, {}, []
    for index, row in enumerate(rows, 1):
        require(valid_row(row), "BAD_ROW")
        stream, item, rev, title, body = row
        edition = (stream, item, rev)
        if edition in known:
            require(known[edition] == (title, body), "CHANGED_EDITION")
            continue
        require(rev == 1 + last.get((stream, item), 0), "NONCONTIGUOUS")
        known[edition] = (title, body)
        last[stream, item] = rev
        keep.append(index)
    return keep


def expected(case, legacy=False):
    """Kept indices are explicit, one-based, and checked against a separate oracle.

    A deliberately rejected last batch contributes no rows and cannot move the head.
    Rejection codes come from the release-specific contract, not the old release.
    """
    batches = case["batches"]
    require(type(batches) is list and 1 <= len(batches) <= 32, "BATCHES")
    for batch in batches:
        require(type(batch) is list and 1 <= len(batch) <= 32 and all(map(valid_row, batch))
                and len({r[0] for r in batch}) == 1, "BAD_BATCH")
    require(len({b[0][0] for b in batches}) <= 2, "TOO_MANY_STREAMS")
    error = case.get("error")
    require(error in (None, "COUNT", "DUPLICATE", "CONFLICT", "REVISION_GAP")
            and not (legacy and error), "WRONG_CONTRACT")
    accepted = batches[:-1] if error else batches
    for batch in accepted:
        require(len({tuple(r[:3]) for r in batch}) == len(batch), "DUPLICATE_IN_BATCH")
    rows = [r for b in accepted for r in b]
    require(canonical(identities(rows)) == canonical(case["kept"]), "ORACLE_CONFLICT")
    kept = case.get("legacy", case["kept"]) if legacy else case["kept"]
    require(type(kept) is list and all(type(i) is int and 1 <= i <= len(rows) for i in kept)
            and kept == sorted(set(kept)), "BAD_RETAINED_INDICES")
    steps, heads, offset = [], {}, 0
    for index, batch in enumerate(batches, 1):
        code = error if error and index == len(batches) else "OK"
        stream = batch[0][0]
        if code == "OK":
            heads[stream] = f"p{index}"
        added = sum(offset < i <= offset + len(batch) for i in kept)
        steps.append(dict(code=code, position=heads.get(stream, "p0"), added=added))
        offset += len(batch)
    return dict(steps=steps, stored=[rows[i-1] for i in kept])


def legacy_store(mod):
    # The old Memory stores only ref/body. Observe receipt identities on actual
    # insertion and cross-check their ref/body against the original store.
    class Tap(mod.Memory):
        def __init__(self):
            super().__init__()
            self.accepted = []

        def append_checked(self, who, row, key):
            before = len(self.rows)
            ok = super().append_checked(who, row, key)
            if len(self.rows) > before:
                self.accepted.append((who, row["ref"], row["revision"], row["title"], row["body"]))
            return ok

        def readback(self):
            require([(r[1], r[2], r[4]) for r in self.rows.values()]
                    == [(w, ref, b) for w, ref, _, _, b in self.accepted], "BASE_READBACK")
            return self.accepted
    return Tap()


def run_case(mod, case):
    legacy = getattr(mod, "legacy", False)
    expected(case, legacy=legacy)
    temp_root = LAB / "tmp" if (LAB / "tmp").is_dir() else None
    with tempfile.TemporaryDirectory(prefix="quality-", dir=temp_root) as tmp:
        path = Path(tmp) / "fixture.sqlite"
        db = legacy_store(mod) if legacy else mod.Ledger(path, private=True)
        session = mod.Session()
        names = list(dict.fromkeys(b[0][0] for b in case["batches"]))
        channels = dict(zip(names, mod.URL))
        aliases = {v: k for k, v in channels.items()}
        for who in channels.values():
            session.channels[who].checkpoint = "p0" if legacy else db.init(who, "p0")

        def readback():
            if legacy:
                return db.readback()
            # Read physical order via an independent connection, not reducer output.
            with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as c:
                return c.execute("SELECT who,ref,rev,title,body FROM record ORDER BY seq").fetchall()

        steps = []
        for i, batch in enumerate(case["batches"], 1):
            who = channels[batch[0][0]]
            before = len(readback())
            rows = [dict(role="assistant", kind="submitted", title="[안건] " + t,
                         body=b, ref=ref, revision=v, bounded=True, cleared=True, identified=True)
                    for _, ref, v, t, b in batch]
            wrong_total = i == len(case["batches"]) and case.get("error") == "COUNT"
            pkt = dict(url=mod.URL[who], identity=True, run="fixture", end=f"p{i}",
                       contiguous=True, latest=True, complete=True, rows=rows,
                       expected=len(rows) + int(wrong_total))
            pkt["from"] = session.channels[who].checkpoint
            status, _ = session.reduce(who, f"t{i}", pkt, db)
            channel = session.channels[who]
            added, position = len(readback()) - before, channel.checkpoint
            step = dict(code=status, position=position, added=added)
            if not legacy:
                if db.position(who) != position:
                    step["ledger_position"] = db.position(who)
                if status == "OK" and canonical(channel.added) != canonical(added):
                    step["reported_added"] = channel.added
            steps.append(step)
        stored = []
        for who, ref, rev, title, body in readback():
            # A missing prefix is a mismatch even if the remaining title matches.
            t = title[5:] if title.startswith("[안건] ") else {"unexpected_title": title}
            stored.append([aliases.get(who, None), ref, rev, t, body])
        return dict(steps=steps, stored=stored)
