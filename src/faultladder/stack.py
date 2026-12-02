"""Score an agent under stacked faults; one ``stack.json`` per run.

Two sweeps extend the compound track, on the same episodes in every condition:

- count: one to five axes perturbed together, at levels 2 and 3;
- level: every pair of axes, both at the same level, at levels 1 to 5.

    uv run python -m faultladder.stack --agent ppo \\
        --checkpoint runs/go1_seed0/model_1319.pt --out results/ppo_default_seed0
"""

import argparse
import json
import time
from importlib.metadata import version
from itertools import combinations
from pathlib import Path
from typing import Any

from faultladder import ladder, score
from faultladder.evaluate import AGENTS
from faultladder.tasks import EVAL_TASK, TASK_ROBOT
from faultladder.tracks import session

STACK_VERSION = "v1"
COUNT_LEVELS = (2, 3)
MAX_FAULTS = 5  # one motor axis plus payload, friction, latency and push
LEVELS = tuple(range(1, score.NUM_LEVELS + 1))


def fault_sets(count: int) -> list[tuple[str, ...]]:
    """Every set of ``count`` axes with at most one motor axis."""
    return [
        axes
        for axes in combinations(score.AXES, count)
        if sum(a in score.MOTOR_AXES for a in axes) <= 1
    ]


def conditions() -> list[tuple[int, tuple[str, ...]]]:
    """(level, axes) of every stacked condition, pairs first within a level."""
    return [
        (level, axes)
        for level in LEVELS
        for count in range(2, (MAX_FAULTS if level in COUNT_LEVELS else 2) + 1)
        for axes in fault_sets(count)
    ]


def _mean(cells: list[dict[str, Any]], key: str) -> float:
    return sum(c[key] for c in cells) / len(cells)


def stack_scores(cells: list[dict[str, Any]]) -> dict[str, Any]:
    """Average the stacked cells by fault count and, for pairs, by level.

    ``by_count`` covers ``COUNT_LEVELS`` only, where every count was run.
    ``interaction`` is observed minus the independent prediction.
    """
    keys = ("observed", "predicted", "weakest", *score.PAIRED_KEYS, "agreement")
    pair_keys = ("pairs_conjunction", "pairs_emergent", "pairs_agreement")
    by_count: dict[str, dict[str, float]] = {}
    for count in range(1, MAX_FAULTS + 1):
        group = [c for c in cells if c["count"] == count and c["level"] in COUNT_LEVELS]
        if not group:
            raise ValueError(f"no cells with {count} faults")
        if count == 1:
            by_count["1"] = {"observed": _mean(group, "observed")}
            continue
        entry = {key: _mean(group, key) for key in keys}
        entry["interaction"] = entry["observed"] - entry["predicted"]
        if count > 2:
            entry |= {key: _mean(group, key) for key in pair_keys}
        by_count[str(count)] = entry
    by_level: dict[str, dict[str, float]] = {}
    for level in LEVELS:
        group = [c for c in cells if c["count"] == 2 and c["level"] == level]
        if not group:
            raise ValueError(f"no pairs at level {level}")
        entry = {key: _mean(group, key) for key in keys}
        entry["interaction"] = entry["observed"] - entry["predicted"]
        by_level[str(level)] = entry
    return {"by_count": by_count, "by_level": by_level}


def evaluate(
    agent: str,
    out_dir: str | Path,
    checkpoint: str | Path | None = None,
    num_envs: int | None = None,
    device: str = "cuda:0",
    seed: int = 0,
    task: str = EVAL_TASK,
    baseline: str | None = None,
    episode_seconds: float | None = None,
) -> dict[str, Any]:
    """Run both sweeps and write ``stack.json``."""
    robot = TASK_ROBOT[task]
    spec = ladder.load(robot)
    start = time.perf_counter()
    env, run, scale = session(
        agent, checkpoint, num_envs, device, seed, task, episode_seconds
    )
    scored = float(spec["scored_seconds"])
    nominal = run((ladder.nominal_cell(),), scored)["score"]
    cells: list[dict[str, Any]] = []
    masks = {}
    for level in LEVELS:
        for axis in score.AXES:
            result = run((ladder.cell(axis, level, robot),), scored)
            masks[level, (axis,)] = result["success"]
            cells.append(
                {
                    "axes": [axis],
                    "level": level,
                    "count": 1,
                    "observed": result["score"],
                    "fall_rate": result["fall_rate"],
                }
            )
    for level, axes in conditions():
        result = run(tuple(ladder.cell(a, level, robot) for a in axes), scored)
        together = result["success"]
        if len(axes) == 2:
            masks[level, axes] = together
        singles = [score.cell_score(masks[level, (a,)]) for a in axes]
        cell = {
            "axes": list(axes),
            "level": level,
            "count": len(axes),
            "observed": result["score"],
            "fall_rate": result["fall_rate"],
            "singles": singles,
            "predicted": score.stack_prediction(singles, nominal),
            "weakest": min(singles),
            **score.stack_outcomes([masks[level, (a,)] for a in axes], together),
        }
        if len(axes) > 2:
            pairs = score.stack_outcomes(
                [masks[level, pair] for pair in combinations(axes, 2)], together
            )
            cell |= {
                "pairs_conjunction": pairs["conjunction"],
                "pairs_emergent": pairs["emergent"],
                "pairs_agreement": pairs["agreement"],
            }
        cells.append(cell)
    report = {
        "stack": STACK_VERSION,
        "ladder": spec["version"],
        "robot": robot,
        "task": task,
        "agent": agent,
        "baseline": baseline or agent,
        "checkpoint": str(checkpoint) if checkpoint else None,
        "seed": seed,
        "episodes_per_cell": env.num_envs,
        "episode_seconds": float(spec["episode_seconds"]) * scale,
        "count_levels": list(COUNT_LEVELS),
        "tolerances": {"lin": score.LIN_TOL, "ang": score.ANG_TOL},
        "device": device,
        "versions": {p: version(p) for p in ("mjlab", "mujoco", "mujoco-warp")},
        "wall_seconds": time.perf_counter() - start,
        "nominal": nominal,
        "scores": stack_scores(cells),
        "cells": cells,
    }
    env.close()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "stack.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent", choices=AGENTS, required=True)
    parser.add_argument("--checkpoint")
    parser.add_argument("--out", required=True, help="directory for stack.json")
    parser.add_argument("--num-envs", type=int)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--task", default=EVAL_TASK)
    args = parser.parse_args()
    report = evaluate(
        args.agent,
        args.out,
        args.checkpoint,
        args.num_envs,
        args.device,
        args.seed,
        args.task,
    )
    print(json.dumps(report["scores"], indent=2))


if __name__ == "__main__":
    main()
