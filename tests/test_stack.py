"""The stacked-fault sweeps."""

import json

import pytest
import torch

from faultladder import score, stack, stack_report


def test_fault_sets_allow_at_most_one_motor_axis():
    assert [len(stack.fault_sets(k)) for k in range(1, 6)] == [7, 18, 22, 13, 3]
    assert stack.fault_sets(6) == []
    for axes in stack.fault_sets(5):
        assert {"payload", "friction", "latency", "push"} < set(axes)


def test_conditions_stack_past_pairs_only_at_the_count_levels():
    conditions = stack.conditions()
    # Pairs at five levels; triples, fours and fives at two levels.
    assert len(conditions) == 5 * 18 + 2 * (22 + 13 + 3)
    assert {len(axes) for level, axes in conditions if level == 4} == {2}
    assert {len(axes) for level, axes in conditions if level == 3} == {2, 3, 4, 5}


def test_stack_prediction_multiplies_the_kept_fractions():
    assert score.stack_prediction([0.9, 0.8, 0.5], 1.0) == pytest.approx(0.36)
    # Nominal 0.8: the faults keep 0.75, 0.5 and 0.5 of it.
    assert score.stack_prediction([0.6, 0.4, 0.4], 0.8) == pytest.approx(0.15)
    assert score.stack_prediction([0.9, 0.8], 1.0) == pytest.approx(
        score.compound_prediction(0.9, 0.8, 1.0)
    )
    # Never above the weakest single fault, and zero without nominal success.
    assert score.stack_prediction([1.0, 0.5], 0.9) == pytest.approx(0.5)
    assert score.stack_prediction([0.0, 0.0], 0.0) == 0.0
    with pytest.raises(ValueError):
        score.stack_prediction([], 1.0)


def test_stack_outcomes_compare_the_conjunction_with_the_stacked_run():
    parts = [
        torch.tensor([1, 1, 1, 1, 0, 1], dtype=torch.bool),
        torch.tensor([1, 1, 1, 0, 1, 1], dtype=torch.bool),
        torch.tensor([1, 1, 0, 1, 1, 1], dtype=torch.bool),
    ]
    together = torch.tensor([1, 0, 0, 1, 0, 0], dtype=torch.bool)
    out = score.stack_outcomes(parts, together)
    # Episodes 0, 1 and 5 succeed under every part; 1 and 5 then fail.
    assert out["conjunction"] == pytest.approx(3 / 6)
    assert out["emergent"] == pytest.approx(2 / 6)
    # Episode 3 fails one part and succeeds together.
    assert out["compensated"] == pytest.approx(1 / 6)
    # The conjunction is right for episodes 0, 2 and 4.
    assert out["agreement"] == pytest.approx(3 / 6)
    with pytest.raises(ValueError):
        score.stack_outcomes(parts, together[:3])
    with pytest.raises(ValueError):
        score.stack_outcomes([], together)


def _cells(observed: float = 0.5) -> list[dict]:
    cells = [
        {"axes": [axis], "level": level, "count": 1, "observed": 0.9}
        for level in stack.LEVELS
        for axis in score.AXES
    ]
    for level, axes in stack.conditions():
        cell = {
            "axes": list(axes),
            "level": level,
            "count": len(axes),
            "observed": observed / len(axes),
            "predicted": 0.8,
            "weakest": 0.9,
            "conjunction": 0.7,
            "emergent": 0.3,
            "compensated": 0.1,
            "agreement": 0.6,
        }
        if len(axes) > 2:
            cell |= {
                "pairs_conjunction": 0.4,
                "pairs_emergent": 0.2,
                "pairs_agreement": 0.8,
            }
        cells.append(cell)
    return cells


def test_stack_scores_average_by_count_and_by_level():
    scores = stack.stack_scores(_cells())
    assert scores["by_count"]["1"] == {"observed": pytest.approx(0.9)}
    assert scores["by_count"]["2"]["observed"] == pytest.approx(0.25)
    assert scores["by_count"]["5"]["observed"] == pytest.approx(0.1)
    assert scores["by_count"]["3"]["interaction"] == pytest.approx(0.5 / 3 - 0.8)
    assert "pairs_emergent" not in scores["by_count"]["2"]
    assert scores["by_count"]["4"]["pairs_emergent"] == pytest.approx(0.2)
    assert set(scores["by_level"]) == {"1", "2", "3", "4", "5"}
    assert scores["by_level"]["5"]["emergent"] == pytest.approx(0.3)


def test_stack_scores_need_every_count_and_level():
    with pytest.raises(ValueError):
        stack.stack_scores([c for c in _cells() if c["count"] != 4])
    with pytest.raises(ValueError):
        stack.stack_scores([c for c in _cells() if c["level"] != 5])


@pytest.mark.slow
def test_evaluate_writes_stack_json_and_the_report_reads_it(tmp_path):
    for name in ("ppo_wide_seed0", "ppo_nodr_seed0"):
        report = stack.evaluate(
            "zero", tmp_path / name, num_envs=2, device="cpu", episode_seconds=0.2
        )
    saved = json.loads((tmp_path / "ppo_wide_seed0" / "stack.json").read_text())
    assert saved["stack"] == "v1"
    assert len(report["cells"]) == 35 + len(stack.conditions())
    # The zero agent fails every episode, so nothing can emerge.
    assert report["scores"]["by_count"]["5"]["observed"] == 0.0
    assert report["scores"]["by_count"]["3"]["pairs_emergent"] == 0.0
    assert report["scores"]["by_count"]["3"]["pairs_agreement"] == 1.0
    text = stack_report.build(tmp_path)
    assert "| PPO wide | 2 |" not in text
    assert "| PPO wide | 1 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |" in text
    assert "### Failures that the pairs do not show" in text
    path = tmp_path / "ppo_nodr_seed0" / "stack.json"
    path.write_text(path.read_text().replace('"stack": "v1"', '"stack": "v0"'))
    with pytest.raises(ValueError):
        stack_report.build(tmp_path)
