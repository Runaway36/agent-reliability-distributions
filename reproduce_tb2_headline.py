#!/usr/bin/env python3
"""Recompute one headline cleaning result from the released TB2 projection.

The projection is a 13-column view of all 52,104 raw Terminal-Bench 2.0
(TB2) rows, with the free-text `steps` column omitted.  It is not a
subsample: every row is present, so the duplicate-name count is exact for
this snapshot.

Expected result: 52,104 rows; 47,152 unique trial_name values; 4,952
duplicate rows spread over 4,952 groups.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJECTION = ROOT / "data" / "tb2_identity_projection.csv.gz"

EXPECTED_SHA256 = "4349ef9f1e4570bb50dfcf5f8e529f52dc14def5bc5549498b74f97cb263268c"
EXPECTED_ROWS = 52104
EXPECTED_UNIQUE = 47152
EXPECTED_DUPLICATES = 4952
EXPECTED_DUPLICATE_GROUPS = 4952
EXPECTED_ROWS_IN_DUPLICATE_GROUPS = 9904


def main() -> None:
    digest = hashlib.sha256(PROJECTION.read_bytes()).hexdigest()
    assert digest == EXPECTED_SHA256, f"projection hash changed: {digest}"

    with gzip.open(PROJECTION, "rt", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        names = [row["trial_name"] for row in reader]

    counts = Counter(names)
    rows = len(names)
    unique = len(counts)
    duplicates = rows - unique
    duplicate_groups = sum(1 for count in counts.values() if count > 1)
    rows_in_duplicate_groups = sum(count for count in counts.values() if count > 1)

    print(f"projection: {PROJECTION.relative_to(ROOT)}")
    print(f"sha256: {digest}")
    print(f"rows: {rows}")
    print(f"unique trial_name values: {unique}")
    print(f"duplicate trial_name rows: {duplicates}")
    print(f"trial_name groups with >1 row: {duplicate_groups}")
    print(f"rows in duplicate-name groups: {rows_in_duplicate_groups}")

    assert rows == EXPECTED_ROWS
    assert unique == EXPECTED_UNIQUE
    assert duplicates == EXPECTED_DUPLICATES
    assert duplicate_groups == EXPECTED_DUPLICATE_GROUPS
    assert rows_in_duplicate_groups == EXPECTED_ROWS_IN_DUPLICATE_GROUPS
    print("PASS: TB2 duplicate-name counts reproduced from the released projection.")


if __name__ == "__main__":
    main()
