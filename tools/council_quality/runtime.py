"""Isolate the source-only CI fixtures. No shell commands, providers or downloads."""
from contextlib import contextmanager
from pathlib import Path
import os
import shutil
import stat
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCES = sorted(p.relative_to(HERE).as_posix() for p in (HERE / "quality").glob("*.py"))
LIMIT = 48 * 1024**2


def need(ok, code):
    if not ok:
        raise ValueError(code)


def plain(path):
    info = path.lstat()
    need(not (stat.S_ISLNK(info.st_mode) or
              getattr(info, "st_file_attributes", 0) & getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0)),
         "INDIRECT_PATH")
    return info


def scratch_path(path):
    """Keep the verified place. Windows also needs the extended path for nested receipts."""
    path = path.resolve(strict=True)
    raw = str(path)
    if os.name != "nt" or raw.startswith("\\\\?\\"):
        return path
    prefix = "\\\\?\\"
    result = Path(prefix + "UNC\\" + raw[2:] if raw.startswith("\\\\") else prefix + raw)
    need(result.samefile(path), "SCRATCH_MISMATCH")
    return result


@contextmanager
def sqlite_fixture_path(observer):
    """Only the disposable SQLite reducer needs a file URI, never a Windows device URI."""
    original = observer.LAB
    value = str(original)
    if os.name != "nt" or not value.startswith("\\\\?\\"):
        yield
        return
    # Python 3.12 converts the device prefix into a URI host named %3F.
    # Scope the directory spelling to this one call in the isolated single-threaded CLI.
    local = Path(value[4:])
    need(local.is_absolute() and local.samefile(original)
         and (local / "tmp").samefile(original / "tmp"), "SQLITE_FIXTURE_PATH")
    try:
        observer.LAB = local
        yield
    finally:
        observer.LAB = original


@contextmanager
def runtime(ci=False):
    scratch = Path(tempfile.gettempdir()).resolve(strict=True)
    need(shutil.disk_usage(scratch).free >= LIMIT, "LOW_SPACE")
    scratch = scratch_path(scratch)
    with tempfile.TemporaryDirectory(dir=scratch, prefix="qlib-council-") as name:
        folder = Path(name)
        need(folder.resolve().parent == scratch, "INVALID_SCRATCH")
        (folder / "tmp").mkdir()
        need("quality" not in sys.modules, "USE_FRESH_INTERPRETER")
        from quality import observer
        from quality.files import verify_files
        observer.LAB = folder
        pins = verify_files(HERE, SOURCES)
        yield folder
        need(pins == verify_files(HERE, SOURCES), "KIT_CHANGED")
