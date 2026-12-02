"""Submission checks and their place on the leaderboard."""

import json
from pathlib import Path

import pytest

from faultladder import submit
from faultladder.leaderboard import build
from faultladder.score import AXES, ladder_scores

ROOT = Path(__file__).parent.parent
META = {
    "name": "Tester",
    "authors": "A. Tester",
    "method": "PPO",
    "training": "nothing",
    "policy_format": "onnx",
}


def _report(levels: list[float], digest: str, agent: str = "onnx") -> dict:
    cells = [{"axis": "nominal", "level": 0, "score": 1.0, "fall_rate": 0.0}]
    cells += [
        {"axis": axis, "level": i + 1, "score": value, "fall_rate": 0.0}
        for axis in AXES
        for i, value in enumerate(levels)
    ]
    scores = ladder_scores({axis: levels for axis in AXES}, 1.0)
    scores["fall_rate"] = 0.0
    return {
        "ladder": "v1",
        "robot": "go1",
        "agent": agent,
        "episodes_per_cell": 4096,
        "episode_seconds": 10.0,
        "scored_seconds": 8.0,
        "tolerances": {"lin": 0.25, "ang": 0.5},
        "checkpoint_sha256": digest,
        "scores": scores,
        "cells": cells,
    }


def _submission(root: Path, levels: list[float], seeds: int = 2) -> Path:
    path = root / "go1" / "tester"
    path.mkdir(parents=True)
    (path / "submission.json").write_text(json.dumps(META))
    for seed in range(seeds):
        (path / f"seed{seed}").mkdir()
        (path / f"seed{seed}" / "ladder.json").write_text(
            json.dumps(_report(levels, f"digest{seed}"))
        )
    return path


def _edit(path: Path, **changes) -> None:
    report = json.loads(path.read_text())
    path.write_text(json.dumps({**report, **changes}))


def test_a_complete_submission_is_valid(tmp_path):
    assert submit.problems(_submission(tmp_path, [1.0, 1.0, 1.0, 1.0, 1.0])) == []


def test_the_template_names_every_required_field():
    template = json.loads((ROOT / "submissions/template/submission.json").read_text())
    assert set(submit.REQUIRED) <= set(template)
    assert template["policy_format"] in submit.FORMATS


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"episodes_per_cell": 64}, "episodes_per_cell"),
        ({"ladder": "v0"}, "ladder"),
        ({"tolerances": {"lin": 0.5, "ang": 1.0}}, "tolerances"),
        ({"scores": None}, "whole ladder"),
        ({"checkpoint_sha256": None}, "digest"),
        ({"checkpoint_sha256": "digest1"}, "same policy file"),
        ({"agent": "ppo"}, "agent"),
        ({"robot": "g1"}, "robot"),
    ],
)
def test_a_run_off_the_protocol_is_reported(tmp_path, changes, message):
    path = _submission(tmp_path, [1.0, 1.0, 1.0, 1.0, 1.0])
    _edit(path / "seed0" / "ladder.json", **changes)
    assert any(message in problem for problem in submit.problems(path))


def test_missing_metadata_and_runs_are_reported(tmp_path):
    path = _submission(tmp_path, [1.0, 1.0, 1.0, 1.0, 1.0], seeds=0)
    _edit(path / "submission.json", training="")
    found = submit.problems(path)
    assert any("training" in problem for problem in found)
    assert any("no seed" in problem for problem in found)


def test_submissions_are_ranked_with_the_baselines(tmp_path):
    results = tmp_path / "results"
    (results / "ppo_default_seed0").mkdir(parents=True)
    (results / "ppo_default_seed0" / "ladder.json").write_text(
        json.dumps(_report([0.9, 0.8, 0.6, 0.4, 0.2], "base", agent="ppo"))
    )
    path = _submission(tmp_path / "submissions", [1.0, 1.0, 1.0, 1.0, 1.0])
    report = build(results, tmp_path / "submissions")
    rows = [line for line in report.splitlines() if line.startswith("| ")]
    assert rows[2].startswith("| Tester (submitted) | 2 | 1.000 ± 0.000 |")
    assert "| PPO default | 1 | 0.580 |" in report
    assert "(submitted)" not in build(results)
    _edit(path / "seed1" / "ladder.json", ladder="v0")
    with pytest.raises(ValueError, match="ladder"):
        build(results, tmp_path / "submissions")


def test_every_committed_submission_is_valid():
    for meta in (ROOT / "submissions").glob("*/*/submission.json"):
        assert submit.problems(meta.parent) == [], meta.parent
