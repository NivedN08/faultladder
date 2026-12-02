"""ONNX policies: the loader, the exporter and scoring one on the ladder."""

import hashlib
from dataclasses import asdict

import pytest
import torch
from mjlab.rl import MjlabOnPolicyRunner
from mjlab.tasks.registry import load_rl_cfg
from torch import nn

from faultladder import evaluate, onnx_policy
from faultladder.tasks import EVAL_TASK


def _export(model: nn.Module, num_obs: int, path) -> None:
    # Fixed batch of 1, as mjlab's exporter writes it.
    torch.onnx.export(
        model,
        (torch.zeros(1, num_obs),),
        str(path),
        input_names=["obs"],
        output_names=["actions"],
        dynamic_axes={},
        dynamo=False,
    )


def test_loader_matches_torch_on_a_batch(tmp_path):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(5, 8), nn.ELU(), nn.Linear(8, 3)).eval()
    _export(model, 5, tmp_path / "policy.onnx")
    policy = onnx_policy.load(tmp_path / "policy.onnx", 5, 3, "cpu")
    obs = torch.randn(16, 5)
    with torch.no_grad():
        expected = model(obs)
    actions = policy({"actor": obs, "critic": torch.zeros(16, 9)})
    assert actions.shape == (16, 3)
    assert torch.allclose(actions, expected, atol=1e-5)


def test_loader_rejects_the_wrong_shapes(tmp_path):
    model = nn.Linear(5, 3).eval()
    _export(model, 5, tmp_path / "policy.onnx")
    with pytest.raises(ValueError, match="observation shape"):
        onnx_policy.load(tmp_path / "policy.onnx", 48, 3, "cpu")
    with pytest.raises(ValueError, match="action shape"):
        onnx_policy.load(tmp_path / "policy.onnx", 5, 12, "cpu")


def test_exported_checkpoint_scores_like_the_checkpoint(tmp_path):
    env, wrapped = evaluate.make_env(4, "cpu", 0)
    runner = MjlabOnPolicyRunner(wrapped, asdict(load_rl_cfg(EVAL_TASK)), None, "cpu")
    checkpoint = tmp_path / "model.pt"
    torch.save({**runner.alg.save(), "iter": 0, "infos": None}, checkpoint)
    exported = onnx_policy.export(checkpoint, tmp_path / "policy.onnx", wrapped)
    obs = wrapped.get_observations()
    with torch.inference_mode():
        expected = runner.get_inference_policy(device="cpu")(obs)
    actions = evaluate.make_policy("onnx", wrapped, exported, "cpu", 0)(obs)
    env.close()
    assert torch.allclose(actions, expected, atol=1e-4)

    report = evaluate.evaluate(
        "onnx",
        tmp_path / "run",
        checkpoint=exported,
        num_envs=4,
        device="cpu",
        only=["nominal"],
        episode_seconds=1.0,
    )
    assert report["agent"] == "onnx"
    assert (
        report["checkpoint_sha256"] == hashlib.sha256(exported.read_bytes()).hexdigest()
    )
