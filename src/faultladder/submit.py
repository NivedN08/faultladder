"""Check a leaderboard submission before it is merged.

A submission is a directory ``submissions/<robot>/<name>/`` holding
``submission.json`` (who, what method, what the policy saw in training) and one
``seed<n>/ladder.json`` per training seed, written by ``faultladder.evaluate``.

uv run python -m faultladder.submit submissions/go1/my_policy
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

from faultladder import ladder, score

REQUIRED = ("name", "authors", "method", "training", "policy_format")
FORMATS = ("onnx", "rsl_rl")
FORMAT_AGENT = {"onnx": "onnx", "rsl_rl": "ppo"}


def seed_dirs(path: Path) -> list[Path]:
    """The ``seed<n>`` run directories of a submission, in seed order."""
    runs = [p for p in path.glob("seed*") if re.fullmatch(r"seed\d+", p.name)]
    return sorted(runs, key=lambda p: int(p.name.removeprefix("seed")))


def problems(path: str | Path) -> list[str]:
    """Everything wrong with the submission at ``path``; empty when it is valid."""
    path = Path(path)
    robot = path.parent.name
    if robot not in ladder.LADDER_FILES:
        return [f"{path} is not under submissions/<robot>/ for a known robot"]
    meta_path = path / "submission.json"
    if not meta_path.is_file():
        return [f"{meta_path} is missing"]
    meta = json.loads(meta_path.read_text())
    found = [
        f"submission.json: {key} is missing or empty"
        for key in REQUIRED
        if not meta.get(key)
    ]
    if meta.get("policy_format") and meta["policy_format"] not in FORMATS:
        found.append(f"submission.json: policy_format must be one of {FORMATS}")
    spec = ladder.load(robot)
    runs = seed_dirs(path)
    if not runs:
        found.append("no seed<n>/ladder.json run")
    digests = []
    for run in runs:
        where = f"{run.name}/ladder.json"
        if not (run / "ladder.json").is_file():
            found.append(f"{where} is missing")
            continue
        report: dict[str, Any] = json.loads((run / "ladder.json").read_text())
        expected = {
            "ladder": spec["version"],
            "robot": robot,
            "episodes_per_cell": spec["episodes"],
            "episode_seconds": spec["episode_seconds"],
            "scored_seconds": spec["scored_seconds"],
            "tolerances": {"lin": score.LIN_TOL, "ang": score.ANG_TOL},
            "agent": FORMAT_AGENT.get(meta.get("policy_format"), "onnx"),
        }
        found += [
            f"{where}: {key} is {report.get(key)!r}, the protocol needs {value!r}"
            for key, value in expected.items()
            if report.get(key) != value
        ]
        if report.get("scores") is None:
            found.append(f"{where} does not cover the whole ladder")
        elif len(report.get("cells", [])) != 1 + len(score.AXES) * score.NUM_LEVELS:
            found.append(f"{where} does not have one result per cell")
        if not report.get("checkpoint_sha256"):
            found.append(f"{where} has no policy digest")
        digests.append(report.get("checkpoint_sha256"))
    if len(set(digests)) != len(digests):
        found.append("two seeds were scored from the same policy file")
    return found


def load_all(root: str | Path, robot: str) -> list[tuple[str, list[dict[str, Any]]]]:
    """(label, ladder runs) of every valid submission for ``robot`` under ``root``."""
    out = []
    for path in sorted((Path(root) / robot).glob("*/submission.json")):
        found = problems(path.parent)
        if found:
            raise ValueError(f"{path.parent}: " + "; ".join(found))
        meta = json.loads(path.read_text())
        runs = [
            json.loads((run / "ladder.json").read_text())
            for run in seed_dirs(path.parent)
        ]
        out.append((f"{meta['name']} (submitted)", runs))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", help="submissions/<robot>/<name>")
    args = parser.parse_args()
    found = problems(args.path)
    for problem in found:
        print(problem)
    if found:
        sys.exit(1)
    print(f"{args.path} is a valid submission")


if __name__ == "__main__":
    main()
