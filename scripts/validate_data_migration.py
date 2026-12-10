#!/usr/bin/env python3
"""Validate recovered public data without requiring protected test files."""

from __future__ import annotations

import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

EXPECTED = {
    "artifacts/generation_trace_v9/data/transformed_dev.jsonl": (100, "3d143c9e07f1d680f7ae343c174f43dbaee4de1cb88670b5a5b7fd62fb047d82"),
    "data/repair_feedback_localized_v4/executor_feedback/repair_train.jsonl": (500, "62d9258f535c533a317bece798b31c7cd3e5d5d3dec916ed59850267eefa5f9c"),
    "data/repair_feedback_localized_v4/executor_feedback/repair_dev.jsonl": (50, "82c53078a95b94780d635353e3079ca9acc8a87ea2024425cec2c18f1e4edd31"),
    "data/repair_feedback_localized_v4/no_feedback/repair_train.jsonl": (500, "2ef31acef6407779ab9a0348ab1816007ea5acca6bb771a1cd2dce6ebd39ac03"),
    "data/repair_feedback_localized_v4/no_feedback/repair_dev.jsonl": (50, "c5b6d1f0496a06ae700e3ff3f98fcd063d6aef7e3b6e3dfa1728f46b429bdd9e"),
    "data/repair_v6_resume/repair_train.jsonl": (500, "2969b9e6d82aad8857f021b702e09d62852689cdc612c6114cd703f0f2914415"),
    "data/repair_v6_resume/repair_dev.jsonl": (49, "9678792b8e71f12d1de0fd80dcda259439d0cbddc96423dc949d91cf58fbafc9"),
}

PROTECTED = {
    "repair_id_test.jsonl",
    "repair_ood_test.jsonl",
    "generation_id_test.jsonl",
}


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def main() -> None:
    failures: list[str] = []
    for relative, (expected_rows, expected_digest) in EXPECTED.items():
        path = ROOT / relative
        if not path.is_file():
            failures.append(f"missing: {relative}")
            continue
        rows = sum(1 for line in path.open("rb") if line.strip())
        actual_digest = digest(path)
        if rows != expected_rows:
            failures.append(f"row count: {relative}: {rows} != {expected_rows}")
        if actual_digest != expected_digest:
            failures.append(f"sha256: {relative}: {actual_digest} != {expected_digest}")

    leaked = sorted(
        str(path.relative_to(ROOT))
        for path in ROOT.rglob("*.jsonl")
        if path.name in PROTECTED
    )
    if leaked:
        failures.append("protected files present: " + ", ".join(leaked))

    if failures:
        raise SystemExit("\n".join(failures))
    print(f"validated {len(EXPECTED)} public JSONL files; no protected tests present")


if __name__ == "__main__":
    main()
