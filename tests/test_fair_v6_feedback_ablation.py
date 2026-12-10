from scripts.run_fair_v6_feedback_ablation import exact_mcnemar, prepare_branch


GRID = {
    "rows": 3,
    "cols": 3,
    "start": [1, 0],
    "goal": [1, 2],
    "obstacles": [[0, 0]],
    "environment_id": "toy",
}


def test_no_feedback_is_step_zero_grid_only_control():
    row = {
        "grid": GRID,
        "candidate_plan": ["up", "right"],
        "branches": {
            "self_feedback": {
                "verification": {
                    "valid": False,
                    "parse_success": True,
                    "first_error_step": 0,
                    "reason": "obstacle_collision",
                }
            }
        },
    }

    branch = prepare_branch(row, "no_feedback")

    assert branch["attempted"] is True
    assert branch["prefix"] == []
    assert branch["resumed_grid"]["start"] == GRID["start"]
    assert branch["feedback"]["first_error_step"] == 0
    assert branch["feedback"]["reason"] is None
    assert branch["blocked_first_action"] is None
    assert "candidate" not in branch["prompt"].lower()
    assert "feedback" not in branch["prompt"].lower()


def test_exact_mcnemar_counts_paired_disagreements():
    result = exact_mcnemar(
        [True, True, False, False],
        [True, False, True, True],
    )

    assert result == {
        "left_only_success": 1,
        "right_only_success": 2,
        "discordant": 3,
        "exact_two_sided_p": 1.0,
    }
