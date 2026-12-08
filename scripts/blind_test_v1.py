"""Prepare a fresh paired ID/OOD blind-test dataset.

This script is intentionally independent of model code. It scans a local checkout
of the legacy repository for previously used environments, generates new 6x6
layouts, constructs paired single-/double-error candidates, and validates every
label with a deterministic Executor. It never reads model predictions.

Do not publish generated JSONL, seed, or label-bearing manifest before evaluation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, deque
from pathlib import Path
from typing import Any, Iterable

ACTIONS = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}
OPPOSITE = {"up": "down", "down": "up", "left": "right", "right": "left"}
ERROR_KINDS = ("action_substitution", "action_deletion", "action_insertion", "premature_stopping")
# Empirical obstacle-count distribution in the prior 163-row held-out pilot.
OBSTACLE_COUNTS = (1, 2, 3, 4, 5)
OBSTACLE_WEIGHTS = (6, 34, 34, 46, 43)


def canonical_layout(rows: int, cols: int, obstacles: Iterable[Iterable[int]]) -> str:
    payload = {"rows": rows, "cols": cols,
               "obstacles": sorted([list(map(int, p)) for p in obstacles])}
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def layout_hash(rows: int, cols: int, obstacles: Iterable[Iterable[int]]) -> str:
    return hashlib.sha256(canonical_layout(rows, cols, obstacles).encode()).hexdigest()


def environment_id(rows: int, cols: int, obstacles: Iterable[Iterable[int]]) -> str:
    # Same identity convention as the legacy project: layout only, not start/goal.
    return "ppnl_" + layout_hash(rows, cols, obstacles)


def walk_json(value: Any, env_ids: set[str], layout_hashes: set[str]) -> None:
    if isinstance(value, list):
        for item in value:
            walk_json(item, env_ids, layout_hashes)
        return
    if not isinstance(value, dict):
        return
    for key in ("environment_id", "env_id"):
        item = value.get(key)
        if isinstance(item, str):
            env_ids.add(item)
    ids = value.get("environment_ids")
    if isinstance(ids, list):
        env_ids.update(x for x in ids if isinstance(x, str))
    rows, cols, obstacles = value.get("rows"), value.get("cols"), value.get("obstacles")
    if rows == 6 and cols == 6 and isinstance(obstacles, list):
        try:
            layout_hashes.add(layout_hash(rows, cols, obstacles))
        except (TypeError, ValueError):
            pass
    grid = value.get("grid")
    if isinstance(grid, dict):
        walk_json(grid, env_ids, layout_hashes)
    for key, item in value.items():
        if key not in {"grid", "obstacles"}:
            walk_json(item, env_ids, layout_hashes)


def scan_legacy_repository(root: Path) -> tuple[set[str], set[str], dict[str, int]]:
    """Scan all tracked-style JSON/JSONL files in a local legacy checkout."""
    env_ids: set[str] = set()
    hashes: set[str] = set()
    scanned = 0
    failures = 0
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in {".json", ".jsonl"}:
            continue
        # Avoid scanning virtual environments, Git internals and generated output.
        if any(part in {".git", ".venv", "venv", "node_modules"} for part in path.parts):
            continue
        try:
            if path.suffix.lower() == ".jsonl":
                with path.open(encoding="utf-8") as handle:
                    for line in handle:
                        if line.strip():
                            walk_json(json.loads(line), env_ids, hashes)
            else:
                walk_json(json.loads(path.read_text(encoding="utf-8")), env_ids, hashes)
            scanned += 1
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            failures += 1
    return env_ids, hashes, {"files_scanned": scanned, "files_unreadable": failures}


def execute(grid: dict[str, Any], plan: list[str]) -> dict[str, Any]:
    rows, cols = grid["rows"], grid["cols"]
    pos = tuple(grid["start"])
    goal = tuple(grid["goal"])
    blocked = {tuple(p) for p in grid["obstacles"]}
    trace = [list(pos)]
    result = {"valid": True, "success": False, "first_error_step": None,
              "reason": None, "final_position": list(pos), "executed_steps": 0,
              "trace": trace}
    for step, action in enumerate(plan):
        if action not in ACTIONS:
            result.update(valid=False, first_error_step=step, reason="invalid_action_token")
            break
        dr, dc = ACTIONS[action]
        nxt = (pos[0] + dr, pos[1] + dc)
        if not (0 <= nxt[0] < rows and 0 <= nxt[1] < cols):
            result.update(valid=False, first_error_step=step, reason="out_of_bounds")
            break
        if nxt in blocked:
            result.update(valid=False, first_error_step=step, reason="obstacle_collision")
            break
        pos = nxt
        result["executed_steps"] += 1
        trace.append(list(pos))
    result["final_position"] = list(pos)
    if result["valid"] and pos == goal:
        result["success"] = True
    elif result["valid"]:
        result.update(first_error_step=len(plan), reason="goal_not_reached")
    return result


def shortest_path(grid: dict[str, Any]) -> list[str] | None:
    start, goal = tuple(grid["start"]), tuple(grid["goal"])
    blocked = {tuple(p) for p in grid["obstacles"]}
    q = deque([(start, [])])
    seen = {start}
    while q:
        pos, path = q.popleft()
        if pos == goal:
            return path
        for action, (dr, dc) in ACTIONS.items():
            nxt = (pos[0] + dr, pos[1] + dc)
            if (0 <= nxt[0] < 6 and 0 <= nxt[1] < 6
                    and nxt not in blocked and nxt not in seen):
                seen.add(nxt)
                q.append((nxt, path + [action]))
    return None


def apply_operation(plan: list[str], op: dict[str, Any]) -> list[str]:
    out = list(plan)
    kind, pos = op["corruption_type"], op["position"]
    if kind == "action_substitution":
        out[pos] = op["replacement_action"]
    elif kind == "action_deletion":
        out.pop(pos)
    elif kind == "action_insertion":
        out.insert(pos, op["inserted_action"])
    elif kind == "premature_stopping":
        out = out[:pos]
    else:
        raise ValueError(kind)
    return out


def operation_candidates(grid: dict[str, Any], plan: list[str], valid_only: bool = False) -> list[dict[str, Any]]:
    candidates = []
    for pos in range(len(plan) + 1):
        for kind in ERROR_KINDS:
            if kind in {"action_substitution", "action_deletion", "premature_stopping"} and pos >= len(plan):
                continue
            choices = tuple(ACTIONS) if kind in {"action_substitution", "action_insertion"} else (None,)
            for action in choices:
                if kind == "action_substitution" and action == plan[pos]:
                    continue
                op = {"corruption_type": kind, "position": pos}
                if kind == "action_substitution":
                    op["replacement_action"] = action
                elif kind == "action_insertion":
                    op["inserted_action"] = action
                candidate = apply_operation(plan, op)
                label = execute(grid, candidate)
                if not label["success"] and (label["valid"] or not valid_only):
                    op["independent_plan"] = candidate
                    op["independent_executor_label"] = label
                    candidates.append(op)
    return candidates


def make_double_error(grid: dict[str, Any], plan: list[str], rng: random.Random):
    candidates = operation_candidates(grid, plan, valid_only=True)
    rng.shuffle(candidates)
    pairs = [(a, b) for i, a in enumerate(candidates) for b in candidates[i + 1:]
             if a["position"] != b["position"]]
    pairs.sort(key=lambda p: p[0]["corruption_type"] == p[1]["corruption_type"])
    for first, second in pairs:
        if "premature_stopping" in (first["corruption_type"], second["corruption_type"]):
            stop = first if first["corruption_type"] == "premature_stopping" else second
            other = second if stop is first else first
            if other["position"] >= stop["position"]:
                continue
        combined = list(plan)
        provenance = []
        for op in sorted((first, second), key=lambda x: x["position"], reverse=True):
            before = list(combined)
            combined = apply_operation(combined, op)
            provenance.append({k: v for k, v in op.items()
                               if k not in {"independent_plan", "independent_executor_label"}})
            provenance[-1]["before_plan"] = before
            provenance[-1]["after_plan"] = list(combined)
            provenance[-1]["independent_plan"] = op["independent_plan"]
            provenance[-1]["independent_executor_label"] = op["independent_executor_label"]
        label = execute(grid, combined)
        if label["success"] or not label["valid"] or label["executed_steps"] != len(combined):
            continue
        observable = True
        for op, other in ((first, second), (second, first)):
            without = execute(grid, apply_operation(plan, other))
            if label["trace"] == without["trace"] and label["final_position"] == without["final_position"]:
                observable = False
                break
        if observable:
            return combined, provenance, label
    return None


def make_single_error(grid: dict[str, Any], plan: list[str], rng: random.Random, kind: str):
    candidates = [op for op in operation_candidates(grid, plan, valid_only=False)
                  if op["corruption_type"] == kind]
    if not candidates:
        return None
    op = rng.choice(candidates)
    corrupted = op["independent_plan"]
    return corrupted, op, op["independent_executor_label"]


def make_nonoptimal(grid: dict[str, Any], shortest: list[str], rng: random.Random):
    positions = list(range(len(shortest) + 1))
    rng.shuffle(positions)
    for pos in positions:
        for action in rng.sample(list(ACTIONS), len(ACTIONS)):
            candidate = shortest[:pos] + [action, OPPOSITE[action]] + shortest[pos:]
            label = execute(grid, candidate)
            if label["valid"] and label["success"] and len(candidate) > len(shortest):
                return candidate
    return None


def generate(seed: int, count: int, forbidden_ids: set[str], forbidden_hashes: set[str]):
    rng = random.Random(seed)
    used_ids = set(forbidden_ids)
    used_hashes = set(forbidden_hashes)
    rows = []
    attempts = 0
    kind_counts: Counter = Counter()
    target_kinds = [ERROR_KINDS[i % len(ERROR_KINDS)] for i in range(count)]
    rng.shuffle(target_kinds)
    while len(rows) < count and attempts < count * 5000:
        attempts += 1
        n_obs = rng.choices(OBSTACLE_COUNTS, weights=OBSTACLE_WEIGHTS, k=1)[0]
        cells = [(r, c) for r in range(6) for c in range(6)]
        obstacles = [list(p) for p in rng.sample(cells, n_obs)]
        digest = layout_hash(6, 6, obstacles)
        eid = environment_id(6, 6, obstacles)
        if digest in used_hashes or eid in used_ids:
            continue
        free = [p for p in cells if list(p) not in obstacles]
        start, goal = rng.sample(free, 2)
        grid = {"environment_id": "synthetic_" + digest, "rows": 6, "cols": 6,
                "start": list(start), "goal": list(goal), "obstacles": sorted(obstacles)}
        shortest = shortest_path(grid)
        if not shortest or len(shortest) < 2:
            continue
        kind = target_kinds[len(rows)]
        single = make_single_error(grid, shortest, rng, kind)
        double = make_double_error(grid, shortest, rng)
        if single is None or double is None:
            continue
        nonoptimal = make_nonoptimal(grid, shortest, rng)
        if nonoptimal is None:
            continue
        base_id = "blind_base_" + hashlib.sha256(
            f"{seed}:{digest}:{start}:{goal}".encode()).hexdigest()
        rows.append({
            "environment_id": grid["environment_id"], "base_sample_id": base_id,
            "grid": grid, "shortest_plan": shortest, "nonoptimal_plan": nonoptimal,
            "id": {"corruption_type": kind, "corrupted_plan": single[0],
                   "executor_label": single[2]},
            "ood": {"corruption_type": [x["corruption_type"] for x in double[1]],
                    "corrupted_plan": double[0], "corruption_provenance": double[1],
                    "executor_label": double[2]},
        })
        kind_counts[kind] += 1
        # Reserve this identity immediately to avoid duplicates in this run.
        used_hashes.add(digest)
        used_ids.add(eid)
    if len(rows) != count:
        raise RuntimeError(f"only generated {len(rows)}/{count} eligible pairs after {attempts} attempts")
    return rows, attempts, dict(kind_counts)


def audit(rows: list[dict[str, Any]], forbidden_ids: set[str], forbidden_hashes: set[str]):
    ids, hashes = [], []
    for row in rows:
        g = row["grid"]
        digest = layout_hash(g["rows"], g["cols"], g["obstacles"])
        legacy_id = environment_id(g["rows"], g["cols"], g["obstacles"])
        ids.append(g["environment_id"])
        hashes.append(digest)
        assert g["environment_id"] == "synthetic_" + digest
        assert legacy_id not in forbidden_ids and digest not in forbidden_hashes
        assert execute(g, row["shortest_plan"])["success"]
        assert execute(g, row["nonoptimal_plan"])["success"]
        assert not execute(g, row["id"]["corrupted_plan"])["success"]
        assert not execute(g, row["ood"]["corrupted_plan"])["success"]
        provenance = row["ood"]["corruption_provenance"]
        assert len(provenance) == 2
        assert provenance[0]["position"] != provenance[1]["position"]
        assert row["ood"]["executor_label"]["valid"]
        assert row["ood"]["executor_label"]["executed_steps"] == len(row["ood"]["corrupted_plan"])
        for op in provenance:
            assert not execute(g, op["independent_plan"])["success"]
            assert op["independent_executor_label"]["valid"]
        replay = list(row["shortest_plan"])
        for op in sorted(provenance, key=lambda x: x["position"], reverse=True):
            replay = apply_operation(replay, op)
        assert replay == row["ood"]["corrupted_plan"]
        combined_label = row["ood"]["executor_label"]
        for op in provenance:
            other = provenance[1] if op is provenance[0] else provenance[0]
            without = execute(g, apply_operation(row["shortest_plan"], other))
            assert (combined_label["trace"], combined_label["final_position"]) != (
                without["trace"], without["final_position"])
    assert len(ids) == len(set(ids)) == len(hashes) == len(set(hashes))
    return {"unique_environments": len(ids), "unique_layout_hashes": len(hashes),
            "id_rows": len(rows), "ood_rows": len(rows), "paired_rows": len(rows),
            "id_error_types": dict(Counter(x["id"]["corruption_type"] for x in rows)),
            "ood_error_combinations": dict(Counter("+".join(x["ood"]["corruption_type"]) for x in rows))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--legacy-repo", type=Path, required=True,
                   help="local full checkout of qingyangli310/AIAA4051_project")
    p.add_argument("--output", type=Path, required=True,
                   help="controlled local directory OUTSIDE any public Git checkout")
    p.add_argument("--seed", type=int, required=True,
                   help="keep this secret until the blind evaluation is complete")
    p.add_argument("--pairs", type=int, default=162)
    args = p.parse_args()
    if not args.legacy_repo.is_dir():
        raise SystemExit("legacy repository path does not exist")
    project_root = Path(__file__).resolve().parents[1]
    if args.output.resolve().is_relative_to(args.legacy_repo.resolve()):
        raise SystemExit("output must be outside the legacy repository")
    if args.output.resolve().is_relative_to(project_root):
        raise SystemExit("output must be outside this public repository")
    env_ids, hashes, scan = scan_legacy_repository(args.legacy_repo)
    if scan["files_unreadable"]:
        raise SystemExit(f"legacy scan incomplete: {scan['files_unreadable']} JSON/JSONL files unreadable; refusing to generate")
    rows, attempts, id_counts = generate(args.seed, args.pairs, env_ids, hashes)
    summary = audit(rows, env_ids, hashes)
    args.output.mkdir(parents=True, exist_ok=False)
    id_rows, ood_rows, pairs = [], [], []
    for row in rows:
        common = {"sample_id": None, "base_sample_id": row["base_sample_id"],
                  "environment_id": row["environment_id"], "grid": row["grid"],
                  "shortest_plan": row["shortest_plan"], "nonoptimal_plan": row["nonoptimal_plan"]}
        iid = "id_" + row["base_sample_id"].removeprefix("blind_base_")
        oid = "ood_" + row["base_sample_id"].removeprefix("blind_base_")
        id_rows.append({**common, "sample_id": iid, **row["id"]})
        ood_rows.append({**common, "sample_id": oid, **row["ood"]})
        pairs.append({"base_sample_id": row["base_sample_id"], "environment_id": row["environment_id"],
                      "id_sample_id": iid, "ood_sample_id": oid})
    def write_jsonl(path, items):
        with path.open("w", encoding="utf-8") as f:
            for item in items:
                f.write(json.dumps(item, sort_keys=True) + "\n")
    write_jsonl(args.output / "id_single_error.jsonl", id_rows)
    write_jsonl(args.output / "ood_double_error.jsonl", ood_rows)
    write_jsonl(args.output / "pair_manifest.jsonl", pairs)
    file_hashes = {}
    for name in ("id_single_error.jsonl", "ood_double_error.jsonl", "pair_manifest.jsonl"):
        file_hashes[name] = hashlib.sha256((args.output / name).read_bytes()).hexdigest()
    manifest = {"dataset": "blind_test_v1", "seed": args.seed, "grid": "6x6",
                "generation_attempts": attempts, "legacy_scan": scan,
                "legacy_environment_ids_scanned": len(env_ids),
                "legacy_layout_hashes_scanned": len(hashes),
                "leakage_audit": summary, "id_generation_error_counts": id_counts, "output_sha256": file_hashes,
                "note": "CONFIDENTIAL: do not publish this manifest or seed before evaluation."}
    (args.output / "manifest.private.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: v for k, v in manifest.items() if k != "seed"}, indent=2))


if __name__ == "__main__":
    main()
