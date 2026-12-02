"""Run a policy exported to ONNX, and export an rsl_rl checkpoint to one.

An ONNX file is data, not code, so it can be scored without trusting its
author. The model takes the task's ``actor`` observation, shape
``(batch, num_obs)``, and returns the action, shape ``(batch, num_actions)``.
Any normalisation belongs inside the model. Policies with memory are not
supported.

uv run python -m faultladder.onnx_policy --checkpoint model.pt --out policy.onnx
"""

import argparse
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
from mjlab.rl import MjlabOnPolicyRunner
from mjlab.tasks.registry import load_rl_cfg, load_runner_cls

from faultladder.tasks import EVAL_TASK

OBS_GROUP = "actor"
BATCH = "batch"


def _tensor_dims(value: Any) -> list[Any]:
    return list(value.type.tensor_type.shape.dim)


def load(
    path: str | Path, num_obs: int, num_actions: int, device: str
) -> Callable[[Any], torch.Tensor]:
    """A policy that runs the ONNX model at ``path`` on the CPU.

    Exporters often fix the batch size to 1; the first dimension of the input
    and output is made symbolic so one call serves every environment.
    """
    model = onnx.load(str(path))
    onnx.checker.check_model(model)
    initialised = {init.name for init in model.graph.initializer}
    inputs = [i for i in model.graph.input if i.name not in initialised]
    if len(inputs) != 1 or len(model.graph.output) != 1:
        raise ValueError(
            f"{path} must have one input and one output, got "
            f"{len(inputs)} and {len(model.graph.output)}; "
            "policies with memory are not supported"
        )
    for value, size, what in (
        (inputs[0], num_obs, "observation"),
        (model.graph.output[0], num_actions, "action"),
    ):
        dims = _tensor_dims(value)
        if len(dims) != 2 or dims[1].dim_value != size:
            shape = [d.dim_value or d.dim_param for d in dims]
            raise ValueError(
                f"{path}: {what} shape is {shape}, the task needs (batch, {size})"
            )
        dims[0].ClearField("dim_value")
        dims[0].dim_param = BATCH
    # Shapes inferred for a batch of 1 would contradict the symbolic batch.
    del model.graph.value_info[:]
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    name = inputs[0].name

    def policy(obs: Any) -> torch.Tensor:
        actor = obs[OBS_GROUP].detach().cpu().numpy().astype(np.float32)
        (actions,) = session.run(None, {name: actor})
        return torch.as_tensor(np.asarray(actions), device=device)

    return policy


def export(
    checkpoint: str | Path, out: str | Path, wrapped: Any, task: str = EVAL_TASK
) -> Path:
    """Write the actor of an rsl_rl checkpoint to ``out`` as ONNX."""
    out = Path(out)
    runner_cls = load_runner_cls(task) or MjlabOnPolicyRunner
    runner = runner_cls(wrapped, asdict(load_rl_cfg(task)), None, "cpu")
    runner.load(
        str(checkpoint), load_cfg={"actor": True}, strict=True, map_location="cpu"
    )
    runner.export_policy_to_onnx(str(out.parent), out.name)
    return out


def main() -> None:
    from faultladder.evaluate import make_env

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="rsl_rl checkpoint")
    parser.add_argument("--out", required=True, help="ONNX file to write")
    parser.add_argument("--task", default=EVAL_TASK)
    args = parser.parse_args()
    env, wrapped = make_env(1, "cpu", 0, args.task)
    print(export(args.checkpoint, args.out, wrapped, args.task))
    env.close()


if __name__ == "__main__":
    main()
