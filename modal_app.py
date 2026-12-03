"""Modal jobs for FaultLadder: GPU benchmark, training and video rendering.

Each command below starts paid GPU time. Run the local checks first
(``./scripts/check.sh``).

    uv run modal run modal_app.py::bench
    uv run modal run --detach modal_app.py::train --seed 0
    uv run modal run modal_app.py::render --run Mjlab-Velocity-Flat-Unitree-Go1/seed0
    uv run modal volume get faultladder-runs <path on the volume> <local path>
"""

import json
from datetime import UTC, datetime
from pathlib import Path

import modal

BASE_TASK = "Mjlab-Velocity-Flat-Unitree-Go1"
NUM_ENVS = 4096
VOLUME_NAME = "faultladder-runs"
RUNS = "/runs"
MINUTES = 60
CPU_CORES = 4.0
MEMORY_MIB = 16384

# Versions must match uv.lock; tests/test_modal_app.py checks them. torch comes
# from PyPI here, which is the CUDA build on Linux (the lockfile uses CPU torch).
IMAGE_PACKAGES = (
    "mjlab==1.6.0",
    "mujoco==3.11.0",
    "mujoco-warp==3.11.0",
    "mjviser==0.0.16",
    "warp-lang==1.17.0",
    "torch==2.14.0",
    "rsl-rl-lib==5.4.2",
    "tensorboard==2.21.0",
    "mediapy==1.2.7",
    "wandb==0.31.2",
    "onnxruntime==1.32.0",
)

# US dollars per second, read from https://modal.com/pricing on 2026-11-21.
GPU_PRICE = {"L4": 0.000222, "A10": 0.000306, "L40S": 0.000542}
CPU_PRICE_PER_CORE = 0.0000131
MEMORY_PRICE_PER_GIB = 0.00000222

# The GPU with the most environment steps per dollar in results/gpu_benchmark.json.
TRAIN_GPU = "L4"
# Modal takes the first of these it has capacity for. On 2026-11-24 four L4
# jobs waited 30 minutes unscheduled; an A10 gives 13% fewer steps per dollar.
TRAIN_GPUS = [TRAIN_GPU, "A10"]


def current_gpu() -> str:
    """The GPU type this container actually got, as a key of ``GPU_PRICE``."""
    import torch

    name = torch.cuda.get_device_name(0).upper()
    for gpu in sorted(GPU_PRICE, key=len, reverse=True):
        if gpu in name:
            return gpu
    raise RuntimeError(f"no price known for GPU {name!r}")


# 1.2 times the iteration where the seed-0 baseline's reward levelled off; see
# results/go1_baseline_curve.json.
ITERATION_BUDGET = 1320

image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.0-runtime-ubuntu24.04", add_python="3.12"
    )
    .entrypoint([])
    # rsl-rl's logger imports GitPython, which needs git. libegl-dev is for
    # headless rendering.
    .apt_install("git", "libegl-dev")
    .uv_pip_install(*IMAGE_PACKAGES)
    .env({"MUJOCO_GL": "egl", "WANDB_MODE": "disabled"})
    .add_local_python_source("faultladder")
    # add_local_python_source copies only .py files; the ladder is package data.
    .add_local_file(
        "src/faultladder/ladder_v1.json", "/root/faultladder/ladder_v1.json"
    )
)
app = modal.App("faultladder", image=image)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
retries = modal.Retries(max_retries=3, initial_delay=0.0)


def price_per_second(gpu: str) -> float:
    """Dollars per second for one container: GPU plus reserved CPU and memory."""
    return (
        GPU_PRICE[gpu]
        + CPU_CORES * CPU_PRICE_PER_CORE
        + MEMORY_MIB / 1024 * MEMORY_PRICE_PER_GIB
    )


def _benchmark(gpu: str, iterations: int, num_envs: int) -> dict:
    import torch

    from faultladder import baseline

    result = baseline.benchmark(
        BASE_TASK, iterations, num_envs, "cuda:0", max_seconds=7 * MINUTES
    )
    result["gpu"] = gpu
    result["gpu_name"] = torch.cuda.get_device_name(0)
    return result


_job = {"cpu": CPU_CORES, "memory": MEMORY_MIB, "retries": retries}


@app.function(gpu="L4", timeout=10 * MINUTES, **_job)
def benchmark_l4(iterations: int = 300, num_envs: int = NUM_ENVS) -> dict:
    return _benchmark("L4", iterations, num_envs)


@app.function(gpu="A10", timeout=10 * MINUTES, **_job)
def benchmark_a10(iterations: int = 300, num_envs: int = NUM_ENVS) -> dict:
    return _benchmark("A10", iterations, num_envs)


@app.function(gpu="L40S", timeout=10 * MINUTES, **_job)
def benchmark_l40s(iterations: int = 300, num_envs: int = NUM_ENVS) -> dict:
    return _benchmark("L40S", iterations, num_envs)


@app.function(gpu=TRAIN_GPUS, timeout=240 * MINUTES, volumes={RUNS: volume}, **_job)
def train(
    task: str = BASE_TASK,
    seed: int = 0,
    iterations: int = ITERATION_BUDGET,
    num_envs: int = NUM_ENVS,
) -> dict:
    """Train one policy. Restarts resume from the newest checkpoint."""
    from faultladder import baseline

    log_dir = Path(RUNS) / task / f"seed{seed}"
    result = baseline.train(
        task, seed, iterations, log_dir, num_envs, "cuda:0", on_save=volume.commit
    )
    result["gpu"] = current_gpu()
    result["price_per_second"] = price_per_second(result["gpu"])
    result["train_cost_usd"] = result["train_seconds"] * result["price_per_second"]
    previous = log_dir / "train.json"
    history = json.loads(previous.read_text()) if previous.exists() else []
    previous.write_text(json.dumps([*history, result], indent=2) + "\n")
    volume.commit()
    print(json.dumps(result, indent=2))
    return result


@app.function(gpu="A10", timeout=30 * MINUTES, volumes={RUNS: volume}, **_job)
def render(
    run: str = f"{BASE_TASK}/seed0",
    checkpoint: str = "",
    task: str = BASE_TASK,
    seconds: float = 20.0,
    cell: str = "",
) -> str:
    """Save a video of a checkpoint (default: the newest) next to the run.

    ``cell`` (e.g. ``push/3``) applies a ladder cell; pass an evaluation task.
    """
    from faultladder import baseline

    log_dir = Path(RUNS) / run
    path = log_dir / checkpoint if checkpoint else baseline.checkpoints(log_dir)[0]
    video = baseline.render(task, path, log_dir / "videos", seconds, cell=cell)
    volume.commit()
    on_volume = str(video.relative_to(RUNS))
    print(f"video on the {VOLUME_NAME} volume: {on_volume}")
    return on_volume


@app.function(gpu=TRAIN_GPUS, timeout=60 * MINUTES, volumes={RUNS: volume}, **_job)
def evaluate(
    name: str,
    agent: str = "ppo",
    baseline: str = "default",
    seed: int = 0,
    run: str = "",
    checkpoint: str = "",
    eval_seed: int = 0,
    num_envs: int = 0,
    only: str = "",
    weights: bytes = b"",
) -> dict:
    """Score an agent on the ladder; writes ``eval/<name>/ladder.json``.

    A PPO agent is the newest checkpoint of ``baseline`` trained with ``seed``
    unless ``run`` (a directory on the volume), ``checkpoint`` or ``weights``
    (the bytes of a checkpoint file) say otherwise.
    """
    from faultladder import baseline as fl_baseline
    from faultladder import evaluate as fl_evaluate
    from faultladder.tasks import BASELINES

    path = None
    task = BASELINES[baseline].eval_task
    if agent in ("ppo", "onnx") and weights:
        file = "model.pt" if agent == "ppo" else "policy.onnx"
        path = Path(RUNS) / "eval" / name / file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(weights)
    elif agent == "ppo":
        run = run or f"{BASELINES[baseline].train_task}/seed{seed}"
        log_dir = Path(RUNS) / run
        if checkpoint:
            path = log_dir / checkpoint
        else:
            path = fl_baseline.checkpoints(log_dir)[0]
    report = fl_evaluate.evaluate(
        agent,
        Path(RUNS) / "eval" / name,
        checkpoint=path,
        num_envs=num_envs or None,
        device="cuda:0",
        seed=eval_seed,
        only=only.split(",") if only else None,
        task=task,
        baseline=baseline if agent in ("ppo", "onnx") else agent,
    )
    report["train_seed"] = seed if agent == "ppo" else None
    report["gpu"] = current_gpu()
    report["cost_usd"] = report["wall_seconds"] * price_per_second(report["gpu"])
    volume.commit()
    return report


@app.function(gpu=TRAIN_GPUS, timeout=90 * MINUTES, volumes={RUNS: volume}, **_job)
def evaluate_tracks(
    name: str,
    agent: str = "ppo",
    baseline: str = "default",
    seed: int = 0,
    eval_seed: int = 0,
    num_envs: int = 0,
) -> dict:
    """Score an agent on the onset and compound tracks; ``eval/<name>/tracks.json``."""
    from faultladder import baseline as fl_baseline
    from faultladder import tracks as fl_tracks
    from faultladder.tasks import BASELINES

    path = None
    task = BASELINES[baseline].eval_task
    if agent == "ppo":
        log_dir = Path(RUNS) / BASELINES[baseline].train_task / f"seed{seed}"
        path = fl_baseline.checkpoints(log_dir)[0]
    report = fl_tracks.evaluate(
        agent,
        Path(RUNS) / "eval" / name,
        checkpoint=path,
        num_envs=num_envs or None,
        device="cuda:0",
        seed=eval_seed,
        task=task,
        baseline=baseline if agent == "ppo" else agent,
    )
    report["train_seed"] = seed if agent == "ppo" else None
    report["gpu"] = current_gpu()
    report["cost_usd"] = report["wall_seconds"] * price_per_second(report["gpu"])
    volume.commit()
    return report


@app.function(gpu=TRAIN_GPUS, timeout=240 * MINUTES, volumes={RUNS: volume}, **_job)
def evaluate_stack(
    name: str,
    agent: str = "ppo",
    baseline: str = "default",
    seed: int = 0,
    eval_seed: int = 0,
    num_envs: int = 0,
) -> dict:
    """Score an agent under stacked faults; ``eval/<name>/stack.json``."""
    from faultladder import baseline as fl_baseline
    from faultladder import stack as fl_stack
    from faultladder.tasks import BASELINES

    path = None
    task = BASELINES[baseline].eval_task
    if agent == "ppo":
        log_dir = Path(RUNS) / BASELINES[baseline].train_task / f"seed{seed}"
        path = fl_baseline.checkpoints(log_dir)[0]
    report = fl_stack.evaluate(
        agent,
        Path(RUNS) / "eval" / name,
        checkpoint=path,
        num_envs=num_envs or None,
        device="cuda:0",
        seed=eval_seed,
        task=task,
        baseline=baseline if agent == "ppo" else agent,
    )
    report["train_seed"] = seed if agent == "ppo" else None
    report["gpu"] = current_gpu()
    report["cost_usd"] = report["wall_seconds"] * price_per_second(report["gpu"])
    volume.commit()
    return report


def _robot(robot: str, out: str) -> tuple[str, Path]:
    """Baseline-name prefix and local results directory of ``robot``."""
    if robot == "go1":
        return "", Path(out)
    return f"{robot}_", Path(out) / robot


# The baselines and seeds trained on each robot.
TRAINED = {
    "go1": ("nodr,default,wide,privileged,recurrent", "0,1,2,3,4"),
    "g1": ("nodr,default,wide,privileged", "0,1,2"),
}


def _runs(robot: str, names: str, seeds: str) -> list[tuple[str, int]]:
    """(baseline, seed) pairs, defaulting to every run trained on ``robot``."""
    names = names or TRAINED[robot][0]
    seeds = seeds or TRAINED[robot][1]
    return [
        (name, int(seed))
        for seed in seeds.split(",")
        for name in names.split(",")
        if name and seed
    ]


@app.local_entrypoint()
def tracks(
    names: str = "",
    seeds: str = "",
    agents: str = "",
    out: str = "results",
    robot: str = "go1",
):
    """Score baselines and seeds (or ``agents``, e.g. zero,random) on the tracks."""
    prefix, results = _robot(robot, out)
    if agents:
        jobs = [(a, a, f"{prefix}default", 0) for a in agents.split(",") if a]
    else:
        jobs = [
            (f"ppo_{name}_seed{seed}", "ppo", prefix + name, seed)
            for name, seed in _runs(robot, names, seeds)
        ]
    for start in range(0, len(jobs), 8):
        batch = jobs[start : start + 8]
        calls = [evaluate_tracks.spawn(prefix + job[0], *job[1:]) for job in batch]
        for job, call in zip(batch, calls, strict=True):
            report = call.get()
            path = results / job[0] / "tracks.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(report, indent=2) + "\n")
            scores = report["scores"]
            print(
                f"{job[0]}: onset {scores['onset']['onset']:.3f} "
                f"(static {scores['onset']['static']:.3f}), "
                f"compound {scores['compound']['compound']:.3f} "
                f"(predicted {scores['compound']['predicted']:.3f}), "
                f"${report['cost_usd']:.2f}",
                flush=True,
            )


@app.local_entrypoint()
def stack(
    names: str = "",
    seeds: str = "",
    out: str = "results",
    robot: str = "go1",
    num_envs: int = 0,
):
    """Score baselines and seeds under stacked faults, eight at a time."""
    prefix, results = _robot(robot, out)
    jobs = _runs(robot, names, seeds)
    for start in range(0, len(jobs), 8):
        batch = jobs[start : start + 8]
        calls = [
            evaluate_stack.spawn(
                f"{prefix}ppo_{name}_seed{seed}",
                "ppo",
                prefix + name,
                seed,
                0,
                num_envs,
            )
            for name, seed in batch
        ]
        for (name, seed), call in zip(batch, calls, strict=True):
            report = call.get()
            path = results / f"ppo_{name}_seed{seed}" / "stack.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(report, indent=2) + "\n")
            by_count = report["scores"]["by_count"]
            print(
                f"ppo_{name}_seed{seed}: "
                + ", ".join(
                    f"{k} faults {v['observed']:.3f}" for k, v in by_count.items()
                )
                + f", ${report['cost_usd']:.2f}",
                flush=True,
            )


@app.local_entrypoint()
def scores(
    names: str = "",
    seeds: str = "",
    out: str = "results",
    robot: str = "go1",
):
    """Score already trained baselines and seeds on the ladder, eight at a time."""
    prefix, results = _robot(robot, out)
    jobs = _runs(robot, names, seeds)
    for start in range(0, len(jobs), 8):
        batch = jobs[start : start + 8]
        calls = [
            evaluate.spawn(f"ppo_{prefix}{name}_seed{seed}", "ppo", prefix + name, seed)
            for name, seed in batch
        ]
        for (name, seed), call in zip(batch, calls, strict=True):
            report = call.get()
            path = results / f"ppo_{name}_seed{seed}" / "ladder.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(report, indent=2) + "\n")
            print(
                f"scored {name} seed {seed}: "
                f"{report['scores']['faultladder']:.3f} (${report['cost_usd']:.2f})",
                flush=True,
            )


@app.local_entrypoint()
def ladder(
    name: str,
    agent: str = "ppo",
    baseline: str = "default",
    seed: int = 0,
    run: str = "",
    checkpoint: str = "",
    eval_seed: int = 0,
    num_envs: int = 0,
    only: str = "",
    out: str = "results",
    robot: str = "go1",
    weights: str = "",
):
    """Score an agent on Modal and save ``<out>/<name>/ladder.json`` locally.

    ``weights`` is a file on this machine, scored as ``baseline``: an rsl_rl
    checkpoint, or with ``--agent onnx`` a policy exported to ONNX.
    """
    prefix, results = _robot(robot, out)
    report = evaluate.remote(
        prefix + name,
        agent,
        prefix + baseline,
        seed,
        run,
        checkpoint,
        eval_seed,
        num_envs,
        only,
        Path(weights).read_bytes() if weights else b"",
    )
    path = results / name / "ladder.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["scores"], indent=2))
    print(f"wrote {path}; about ${report['cost_usd']:.2f} of GPU time")


@app.local_entrypoint()
def baselines(
    names: str = "nodr,default,wide,privileged",
    seeds: str = "0,1,2",
    iterations: int = ITERATION_BUDGET,
    out: str = "results",
    robot: str = "go1",
):
    """Train each baseline and seed (four jobs at a time), then score it."""
    from faultladder.tasks import BASELINES

    prefix, results = _robot(robot, out)

    jobs = [(name, int(seed)) for seed in seeds.split(",") for name in names.split(",")]
    for start in range(0, len(jobs), 4):
        batch = jobs[start : start + 4]
        calls = [
            train.spawn(BASELINES[prefix + name].train_task, seed, iterations)
            for name, seed in batch
        ]
        for (name, seed), call in zip(batch, calls, strict=True):
            result = call.get()
            print(
                f"trained {name} seed {seed} on {result['gpu']}: "
                f"${result['train_cost_usd']:.2f}",
                flush=True,
            )
        calls = [
            evaluate.spawn(f"ppo_{prefix}{name}_seed{seed}", "ppo", prefix + name, seed)
            for name, seed in batch
        ]
        for (name, seed), call in zip(batch, calls, strict=True):
            report = call.get()
            path = results / f"ppo_{name}_seed{seed}" / "ladder.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(report, indent=2) + "\n")
            print(
                f"scored {name} seed {seed}: {report['scores']['faultladder']:.3f} "
                f"(${report['cost_usd']:.2f})",
                flush=True,
            )


@app.local_entrypoint()
def bench(
    iterations: int = 300,
    num_envs: int = NUM_ENVS,
    gpus: str = "L4,A10,L40S",
    out: str = "results/gpu_benchmark.json",
):
    """Time training on each GPU type and write steps per dollar to ``out``."""
    jobs = {"L4": benchmark_l4, "A10": benchmark_a10, "L40S": benchmark_l40s}
    calls = {gpu: jobs[gpu].spawn(iterations, num_envs) for gpu in gpus.split(",")}
    results = {}
    for gpu, call in calls.items():
        result = call.get()
        price = price_per_second(gpu)
        result["price_per_second"] = price
        result["price_per_hour"] = price * 3600
        result["env_steps_per_dollar"] = result["env_steps_per_second"] / price
        result["job_cost_usd"] = result["total_seconds"] * price
        results[gpu] = result
    best = max(results, key=lambda gpu: results[gpu]["env_steps_per_dollar"])
    report = {
        "command": f"uv run modal run modal_app.py::bench --iterations {iterations} "
        f"--num-envs {num_envs} --gpus {gpus}",
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "task": BASE_TASK,
        "price_note": "list prices from modal.com/pricing on 2026-11-21, for one "
        f"GPU plus {CPU_CORES:g} reserved CPU cores and {MEMORY_MIB // 1024} GiB "
        "of memory; job_cost_usd leaves out container start-up time",
        "results": results,
        "most_steps_per_dollar": best,
    }
    Path(out).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


@app.local_entrypoint()
def videos(
    baseline: str = "default",
    seed: int = 0,
    level: int = 3,
    seconds: float = 10.0,
    out: str = "scratch/videos",
):
    """Render a no-fault video and one per axis at ``level``, saved to ``out``."""
    from faultladder.score import AXES
    from faultladder.tasks import BASELINES

    entry = BASELINES[baseline]
    run = f"{entry.train_task}/seed{seed}"
    cells = ["", *(f"{axis}/{level}" for axis in AXES)]
    calls = [render.spawn(run, "", entry.eval_task, seconds, cell) for cell in cells]
    Path(out).mkdir(parents=True, exist_ok=True)
    for cell, call in zip(cells, calls, strict=True):
        path = Path(out) / f"{baseline}_{cell.replace('/', '_') or 'nominal'}.mp4"
        path.write_bytes(b"".join(volume.read_file(call.get())))
        print(f"wrote {path}", flush=True)
