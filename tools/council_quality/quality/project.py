"""Only program inputs and expected results are part of this distribution."""
from pathlib import Path

from .files import digest, load, require
from .gate import canonical
from .observer import expected


def receipt_tests():
    rows = load(Path(__file__).resolve().parents[1] / "checks.json")
    cases = [{k:v for k,v in row.items() if k != "adapter"}
             for _,row in sorted(rows.items()) if row["adapter"] == "receipt"]
    for case in cases:
        require(canonical(expected(case["input"])) == canonical(case["expected"]), "WRONG_ORACLE")
    require(digest(cases) == "e6f481944389daa7fdf607da609905a60f36bba50cdc4853f5e46f37a0d0f539",
            "RECEIPT_SUITE_CHANGED")
    return cases
