"""Proof reuse keys identify measurements. An independent checksum covers their dates."""
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from .files import canonical, child, digest, load, plain, read, require, sha, write_json
from .observer import LAB

def envelope(bundle):
    require(set(bundle) == {"proof", "proof_sha256", "started_at", "finished_at"}
            and digest(bundle["proof"]) == bundle["proof_sha256"], "PROOF_CHANGED")
    start, end = (datetime.fromisoformat(bundle[k]) for k in ("started_at", "finished_at"))
    require(start.tzinfo is not None and end.tzinfo is not None
            and start <= end <= datetime.now(timezone.utc), "INVALID_RUN_TIMES")
    return bundle | {"record_sha256": digest(bundle)}


def reread(path):
    result = load(path)
    checksum = result.pop("record_sha256", None)
    require(digest(result) == checksum, "DATING_OR_PROOF_CHANGED")
    require(result["proof_sha256"] == path.stem, "UNEXPECTED_PROOF_NAME")
    return envelope(result)


def persist(evidence, bundle):
    """Write once per unique result. Retain the first observation and its actual dates."""
    record = envelope(bundle)
    plain(evidence)
    folder = evidence / "proofs"
    folder.mkdir(exist_ok=True)
    plain(folder)
    path = folder / (record["proof_sha256"] + ".json")
    if not path.exists():
        write_json(path, record)
    previous = reread(path)
    require(previous["proof_sha256"] == record["proof_sha256"], "BAD_STORED_PROOF")
    return path


def probe_time(change):
    require(change in ("edit-finish", "unchanged"), "TIME_CASE")
    with tempfile.TemporaryDirectory(prefix="quality-", dir=LAB / "tmp") as tmp:
        folder = Path(tmp)
        save = lambda data: persist(folder, data)
        proof = {"status": "PASS"}
        data = dict(proof=proof, proof_sha256=digest(proof),
                    started_at="2001-01-01T10:20:30+00:00", finished_at="2001-01-01T10:20:31+00:00")
        path = save(data)
        if change == "edit-finish":
            changed = load(path) | {"finished_at": "2001-01-01T10:20:32+00:00"}
            path.write_bytes(canonical(changed))
        try:
            observed = save(data)
        except ValueError as exc:
            if str(exc) == "DATING_OR_PROOF_CHANGED":
                return "REJECTED"
            raise
        return "REUSED" if observed == path else "OTHER_FILE"
