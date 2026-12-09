"""Verify recovered Job 909760 data, labels and all 150 pair mappings."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.executor.executor import execute_plan


def main():
    data = ROOT / "data/obstacle_pairs_v5"
    for line in (data / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ", 1)
        assert hashlib.sha256((data / name).read_bytes()).hexdigest() == expected, name
    manifest = json.loads((data / "manifest.json").read_text())
    report = json.loads((ROOT / "results/generator_v9_verifier_text_v9_dev100/movement_training_report.json").read_text())
    splits = {}
    for split, count in (("train", 1000), ("dev", 50)):
        path = data / f"verification_{split}.jsonl"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest == manifest["sha256"][path.name] == report[f"{split}_sha256"]
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        assert len(rows) == count
        assert len({r["example_id"] for r in rows}) == count
        for row in rows:
            result = execute_plan(row["grid"], row["candidate_plan"])
            for key, value in row["executor_label"].items():
                assert result[key] == value, (row["example_id"], key)
        splits[split] = rows
    assert not ({r["grid"]["environment_id"] for r in splits["train"]} &
                {r["grid"]["environment_id"] for r in splits["dev"]})
    by_id = {r["example_id"]: r for r in splits["train"]}
    pairs = [json.loads(line) for line in (data / "pair_mapping_150.jsonl").read_text().splitlines()]
    assert len(pairs) == len({p["pair_id"] for p in pairs}) == 150
    assert {p["valid_example_id"] for p in pairs} == {
        r["example_id"] for r in splits["train"] if r.get("origin") == "moved_obstacle_counterfactual"}
    for pair in pairs:
        good, bad = by_id[pair["valid_example_id"]], by_id[pair["collision_example_id"]]
        assert good["source_collision_id"] == bad["example_id"]
        assert good["pair_id"] == bad["pair_id"] == pair["pair_id"]
        assert good["candidate_plan"] == bad["candidate_plan"] == pair["candidate_plan"]
        assert good["executor_label"]["success"]
        assert bad["executor_label"]["reason"] == "obstacle_collision"
        for prefix, row in (("valid", good), ("collision", bad)):
            assert pair[f"{prefix}_grid"] == row["grid"]
            assert pair[f"{prefix}_label"] == row["executor_label"]
        for key in ("base_sample_id", "replaced_valid_id", "source_collision_origin",
                    "moved_obstacle_from", "moved_obstacle_to"):
            assert pair[key] == good[key]
        old = {tuple(c) for c in bad["grid"]["obstacles"]}
        new = {tuple(c) for c in good["grid"]["obstacles"]}
        assert old - new == {tuple(pair["moved_obstacle_from"])}
        assert new - old == {tuple(pair["moved_obstacle_to"])}
    assert dict(Counter(p["source_collision_origin"] for p in pairs)) == manifest["pair_source_origins"]
    print("Verified original hashes, 1000 Train / 50 Dev labels, disjoint environments and all 150 pair mappings.")


if __name__ == "__main__":
    main()
