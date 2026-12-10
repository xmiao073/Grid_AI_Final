"""Paired V6 feedback ablation with one checkpoint and one decoding protocol.

No-feedback resumes from the original start (step 0). Self-feedback and
Executor-feedback resume from their respective diagnosed error steps. All
three branches use the same Resume Repair V6 checkpoint, Trace prompt, beam
width, candidate rows, and executor.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from copy import deepcopy
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from generation_trace_v9.state_format import build_trace_prompt
from src.executor.executor import execute_plan
from src.models.output_parser import parse_trace
from src.models.prompts import _position_after_prefix
from src.pipeline import executor_feedback


CONDITIONS = ("no_feedback", "self_feedback", "executor_feedback")


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def exact_mcnemar(left: list[bool], right: list[bool]) -> dict:
    left_only = sum(a and not b for a, b in zip(left, right, strict=True))
    right_only = sum(b and not a for a, b in zip(left, right, strict=True))
    discordant = left_only + right_only
    if discordant == 0:
        p_value = 1.0
    else:
        tail = sum(
            math.comb(discordant, k)
            for k in range(min(left_only, right_only) + 1)
        )
        p_value = min(1.0, 2.0 * tail / (2**discordant))
    return {
        "left_only_success": left_only,
        "right_only_success": right_only,
        "discordant": discordant,
        "exact_two_sided_p": p_value,
    }


def feedback_for(row: dict, condition: str, candidate_result: dict) -> dict | None:
    if condition == "no_feedback":
        return {
            "valid": False,
            "parse_success": True,
            "first_error_step": 0,
            "reason": None,
            "feedback_kind": "none_step0_control",
        }
    if condition == "self_feedback":
        return row["branches"]["self_feedback"]["verification"]
    return executor_feedback(candidate_result)


def prepare_branch(row: dict, condition: str) -> dict:
    grid = row["grid"]
    candidate = row["candidate_plan"]
    candidate_result = execute_plan(grid, candidate)
    feedback = feedback_for(row, condition, candidate_result)
    should_repair = condition != "self_feedback" or (
        isinstance(feedback, dict)
        and feedback.get("parse_success") is not False
        and feedback.get("valid") is False
    )
    if not should_repair:
        return {
            "condition": condition,
            "feedback": feedback,
            "attempted": False,
            "candidate_result": candidate_result,
            "repaired_plan": candidate,
            "final_result": candidate_result,
            "routing_status": "self_feedback_did_not_reject",
        }

    step = feedback.get("first_error_step") if isinstance(feedback, dict) else None
    if type(step) is not int or not 0 <= step <= len(candidate):
        return {
            "condition": condition,
            "feedback": feedback,
            "attempted": False,
            "candidate_result": candidate_result,
            "repaired_plan": candidate,
            "final_result": candidate_result,
            "routing_status": "invalid_feedback_step",
        }
    resumed = deepcopy(grid)
    resumed["start"] = _position_after_prefix(grid, candidate, step)
    prefix = candidate[:step]
    if resumed["start"] == resumed["goal"]:
        final = execute_plan(grid, prefix)
        return {
            "condition": condition,
            "feedback": feedback,
            "attempted": False,
            "candidate_result": candidate_result,
            "repaired_plan": prefix,
            "final_result": final,
            "routing_status": "already_at_goal",
        }
    blocked = None
    if (
        condition != "no_feedback"
        and step < len(candidate)
        and feedback.get("reason") in ("obstacle_collision", "out_of_bounds")
    ):
        blocked = candidate[step]
    return {
        "condition": condition,
        "feedback": feedback,
        "attempted": True,
        "candidate_result": candidate_result,
        "resumed_grid": resumed,
        "prefix": prefix,
        "blocked_first_action": blocked,
        "prompt": build_trace_prompt(resumed),
        "routing_status": "repair_attempted",
    }


def infer_attempts(attempts: list[dict], checkpoint: Path, device: str,
                   batch_size: int, beams: int, max_new_tokens: int) -> None:
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    dtype = torch.float16 if device == "mps" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        checkpoint, local_files_only=True, dtype=dtype
    ).to(device).eval()

    for offset in range(0, len(attempts), batch_size):
        batch_attempts = attempts[offset:offset + batch_size]
        encoded = tokenizer(
            [item["prompt"] for item in batch_attempts],
            return_tensors="pt",
            padding=True,
            truncation=False,
        ).to(device)
        with torch.inference_mode():
            generated = model.generate(
                **encoded,
                do_sample=False,
                num_beams=beams,
                num_return_sequences=beams,
                max_new_tokens=max_new_tokens,
            )
        decoded = tokenizer.batch_decode(generated, skip_special_tokens=True)
        for index, item in enumerate(batch_attempts):
            options = decoded[index * beams:(index + 1) * beams]
            selected = None
            selected_parsed = None
            for option in options:
                parsed = parse_trace(option, item["resumed_grid"])
                if parsed["parse_success"] and (
                    item["blocked_first_action"] is None
                    or (parsed["plan"] and parsed["plan"][0] != item["blocked_first_action"])
                ):
                    selected, selected_parsed = option, parsed
                    break
            if selected_parsed is None:
                selected = options[0]
                selected_parsed = {"parse_success": False, "plan": []}
            repaired = (
                item["prefix"] + selected_parsed["plan"]
                if selected_parsed["parse_success"]
                else []
            )
            item.update({
                "raw_output": selected,
                "decoding_candidates": options,
                "parse_success": selected_parsed["parse_success"],
                "repaired_plan": repaired,
                "final_result": execute_plan(item["original_grid"], repaired),
            })
        print(
            json.dumps(
                {
                    "completed_attempts": min(offset + batch_size, len(attempts)),
                    "total_attempts": len(attempts),
                }
            ),
            flush=True,
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--id-archive", type=Path, required=True)
    parser.add_argument("--ood-archive", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--beams", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)

    all_records = []
    attempts = []
    sources = {"id_single_error": args.id_archive, "ood_double_error": args.ood_archive}
    for split, archive in sources.items():
        rows = read_jsonl(archive)
        if args.limit is not None:
            rows = rows[:args.limit]
        for row in rows:
            record = {
                "split": split,
                "base_sample_id": row["base_sample_id"],
                "grid": row["grid"],
                "candidate_plan": row["candidate_plan"],
                "branches": {},
            }
            for condition in CONDITIONS:
                branch = prepare_branch(row, condition)
                branch["original_grid"] = row["grid"]
                record["branches"][condition] = branch
                if branch["attempted"]:
                    attempts.append(branch)
            all_records.append(record)

    started = time.perf_counter()
    infer_attempts(attempts, args.checkpoint, args.device, args.batch_size,
                   args.beams, args.max_new_tokens)
    elapsed = time.perf_counter() - started

    summary = {}
    tests = {}
    for split in sources:
        split_rows = [row for row in all_records if row["split"] == split]
        summary[split] = {}
        outcomes = {}
        for condition in CONDITIONS:
            branches = [row["branches"][condition] for row in split_rows]
            outcomes[condition] = [
                branch["final_result"]["success"] is True for branch in branches
            ]
            successes = sum(outcomes[condition])
            summary[split][condition] = {
                "examples": len(branches),
                "success": successes,
                "success_rate": successes / len(branches),
                "repair_attempts": sum(branch["attempted"] for branch in branches),
                "parse_failures": sum(
                    branch.get("parse_success") is False for branch in branches
                ),
            }
        tests[split] = {}
        for left, right in (("no_feedback", "self_feedback"),
                            ("no_feedback", "executor_feedback"),
                            ("self_feedback", "executor_feedback")):
            tests[split][f"{left}_vs_{right}"] = exact_mcnemar(
                outcomes[left], outcomes[right]
            )

    args.output.mkdir(parents=True)
    with (args.output / "records.jsonl").open("w", encoding="utf-8") as handle:
        for record in all_records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    report = {
        "experiment": "fair_v6_feedback_localization_ablation",
        "posthoc_exposed_test": True,
        "fairness_controls": {
            "same_checkpoint": True,
            "same_candidate_rows": True,
            "same_trace_protocol": True,
            "same_decoding": True,
            "no_feedback_control": "resume from original start (step 0); no diagnosis used",
            "only_treatment": "feedback-selected resume step and error-aware first-action filtering",
        },
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": sha256(args.checkpoint / "model.safetensors"),
        "archives": {
            split: {"path": str(path), "sha256": sha256(path)}
            for split, path in sources.items()
        },
        "decoding": {
            "device": args.device,
            "num_beams": args.beams,
            "max_new_tokens": args.max_new_tokens,
            "do_sample": False,
        },
        "elapsed_seconds": elapsed,
        "summary": summary,
        "paired_exact_mcnemar": tests,
    }
    (args.output / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
