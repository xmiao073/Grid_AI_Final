import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import blind_test_v1 as b


def test_layout_hash_is_order_invariant():
    assert b.layout_hash(6, 6, [[1, 2], [3, 4]]) == b.layout_hash(6, 6, [[3, 4], [1, 2]])


def test_executor_valid_goal_and_failure():
    g = {"rows": 6, "cols": 6, "start": [0, 0], "goal": [0, 2], "obstacles": []}
    assert b.execute(g, ["right", "right"])["success"]
    assert b.execute(g, ["down"])["reason"] == "goal_not_reached"


def test_shortest_path():
    g = {"rows": 6, "cols": 6, "start": [0, 0], "goal": [0, 2], "obstacles": [[1, 1]]}
    assert b.shortest_path(g) == ["right", "right"]


def test_environment_identity_matches_legacy_convention():
    obstacles = [[0, 1], [2, 3]]
    assert b.environment_id(6, 6, obstacles) == "ppnl_" + b.layout_hash(6, 6, obstacles)


def test_double_error_requires_distinct_positions_and_full_execution():
    g = {"rows": 6, "cols": 6, "start": [2, 0], "goal": [2, 5], "obstacles": []}
    result = b.make_double_error(g, ["right"] * 5, __import__("random").Random(9))
    assert result is not None
    plan, provenance, label = result
    assert len(provenance) == 2
    assert provenance[0]["position"] != provenance[1]["position"]
    assert label["valid"] and not label["success"]
    assert label["executed_steps"] == len(plan)
