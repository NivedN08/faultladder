# Submitting a policy

Anyone can add a policy to the leaderboard. A submission is a pull request
that adds one directory; the table is regenerated from it, never edited by
hand.

## 1. Export the policy to ONNX

The policy must take the `actor` observation of mjlab's
`Mjlab-Velocity-Flat-Unitree-Go1` task (48 values; the G1 task for
`--robot g1`) and return joint position actions (12 for the Go1), in the
task's order and scale. The ONNX model has one input `(batch, num_obs)` and
one output `(batch, num_actions)`; put any observation normalisation inside
it. A fixed batch of 1 is fine. Policies with memory are not supported yet.

An ONNX file is data and is safe to score. An rsl_rl checkpoint is a PyTorch
pickle and can run code when loaded, so convert it first:

```sh
uv run python -m faultladder.onnx_policy --checkpoint model.pt --out policy.onnx
```

How the policy was trained is up to you: any algorithm, library or simulator.

## 2. Score it

On Modal (about $0.40 per run on an A10):

```sh
uv run modal run modal_app.py::ladder --agent onnx --weights policy.onnx \
  --name seed0 --out submissions/go1/my_policy
```

Or on your own GPU:

```sh
uv run python -m faultladder.evaluate --agent onnx --checkpoint policy.onnx \
  --out submissions/go1/my_policy/seed0 --device cuda:0
```

Do not change `--num-envs`, the seed or the tolerances. Score one policy per
training seed (`seed0`, `seed1`, ...); three or more seeds get a confidence
interval.

## 3. Describe it

Copy `submissions/template/submission.json` to
`submissions/go1/my_policy/submission.json` and fill it in. `training` matters
most: say which ladder axes the policy saw in training, up to which level, and
whether alone or combined. A policy trained on the ladder's own levels is
allowed, but readers must be able to tell.

## 4. Check and open the pull request

```sh
uv run python -m faultladder.submit submissions/go1/my_policy
uv run python -m faultladder.leaderboard
```

The first command lists anything off the protocol; CI runs the same check.
Commit the directory and the regenerated `results/leaderboard.md`. Do not
commit the policy file; link it in `policy_url` so others can rescore it. Each
`ladder.json` records the SHA-256 of the file that was scored.

Maintainers may rescore a submission. A rescore that differs by more than 0.02
(gate G6) is treated as a failed reproduction.
