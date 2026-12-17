"""Local data primitives. Inputs are data, never shell commands."""
import hashlib
import json
import os
import re
import stat
from datetime import datetime, timezone
from pathlib import Path

from .gate import canonical, text


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def now():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(value):
    return sha(canonical(value))


def loads(raw):
    def unique(pairs):
        obj = {}
        for k, v in pairs:
            require(k not in obj, "DUPLICATE_KEY")
            obj[k] = v
        return obj

    def reject(_):
        raise ValueError("NON_FINITE")

    if isinstance(raw, bytes):
        raw = raw.decode("utf-8-sig")
    obj = json.loads(raw, object_pairs_hook=unique, parse_constant=reject)
    canonical(obj)  # rejects overflowing floats and invalid Unicode
    return obj


def plain(path):
    info = path.lstat()
    require(not (stat.S_ISLNK(info.st_mode) or
                 getattr(info, "st_file_attributes", 0) & getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0)),
            "LINK_NOT_ALLOWED")
    return info


def read(path):
    info = plain(path)
    require(stat.S_ISREG(info.st_mode) and info.st_size <= 16 * 1024**2, "INVALID_FILE")
    return path.read_bytes()


def load(path):
    return loads(read(path))


def child(root, name):
    require(text(name) and not re.search(r'[\\:\x00-\x1f<>|"?*]', name), "INVALID_PATH")
    path = root
    for part in name.split("/"):
        require(part not in ("", ".", "..") and part == part.strip().rstrip(".")
                and part.lower() not in (".git", ".ssh", ".aws", ".azure", "auth.json",
                                         "credentials", "credentials.json", "id_rsa", "id_ed25519")
                and not part.lower().startswith(".env")
                and not part.lower().endswith((".pem", ".key", ".p12", ".pfx", ".dpapi")),
                "INVALID_PATH")
        path = path / part
        plain(path)
    require(path.resolve().is_relative_to(root.resolve()), "OUTSIDE_ROOT")
    return path


def write_new(path, raw):
    """Exclusive creation. Interruption leaves a detectable incomplete record."""
    with path.open("xb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    require(read(path) == raw, "WRITE_READBACK")


def write_json(path, obj):
    write_new(path, canonical(obj) + b"\n")


def valid_id(name):
    return (text(name) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", name)
            and not re.fullmatch(r"(?i)con|prn|aux|nul|com\d|lpt\d", name))


def verify_files(root, paths):
    require(type(paths) is list and paths, "NO_TARGETS")
    result = {}
    seen = set()
    for name in paths:
        p = child(root, name)
        info = plain(p)
        require((info.st_dev, info.st_ino) not in seen and info.st_size, "DUPLICATE_OR_EMPTY")
        seen.add((info.st_dev, info.st_ino))
        result[name] = sha(read(p))
    return result
