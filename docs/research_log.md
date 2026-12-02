# Research log

A running record of what was tried, why, and what came of it, kept for the
paper. Numbers here are copied from generated reports; the reports and the
JSON under `results/` are the source of truth. Costs are list price times
in-job time (`results/spend.csv`). Add an entry per experiment: question,
setup, command, result, reading, limits.

## Protocol in force

- Robots: Unitree Go1 (validated), Unitree G1 (experimental). Simulator:
  mjlab 1.6.0 on MuJoCo Warp 3.11, 50 Hz control.
- Ladder `ladder_v1`: seven axes (hip, thigh, calf motor strength; payload;
  friction; latency; push), five levels each, plus a nominal cell. 4,096
  episodes per cell, 10 s episodes, last 8 s scored, one command per episode
  with speed at least 0.4 m/s.
- Success: no fall, mean planar velocity error at most 0.25 m/s, mean yaw-rate
  error at most 0.5 rad/s. Cell score is the success fraction, axis score the
  mean over levels 1 to 5, FaultLadder score the mean over axes.
- Gates: G1 nominal, G2 floor, G3 separation, G4 informative, G5 solvable,
  G6 repeatable (`results/gate.md`).
- Training: PPO from rsl-rl 5.4.2. Go1 1,320 iterations (budget read from the
  reward plateau of a 3,000-iteration run), G1 5,000 iterations.

## 1. Ladder calibration (2026-11-22 to 2026-11-24)

- Question: do five levels per axis grade a policy from near 1 to near 0?
- Round 1: payload changed to 0.12 to 0.6 of body mass. Round 2: latency
  1 to 5 steps became 0.5, 1, 2, 3, 5 and push 0.5 to 2.5 m/s became 0.5 to
  1.5 m/s, because both fell from near 1 to near 0 within one level.
- Result: all six gates pass on Go1; ladder frozen as v1 after two of the
  three allowed rounds.
- Limits: latency is still steep for the default policy (level 2 about 0.77,
  level 3 about 0.01). Payload and latency are nearly solved by wide.

## 2. Baselines and two training bugs (2026-11-24)

- Baselines: no randomisation, default (mjlab's task), wide (every axis
  randomised up to level 3), privileged (wide plus 16 fault parameters
  observed), recurrent (wide with an LSTM, never told the fault).
- Bugs found in wide training: the payload event overwrote the base
  centre-of-mass shift, and pushes were applied in the world frame instead of
  the heading frame. Both fixed, wide and privileged retrained.
- Effect of the fix: wide 0.844 to 0.846, privileged 0.873 to 0.874. Real
  bugs, no change to the ranking.
- Result, five seeds, mean and 95% interval: privileged 0.874 ± 0.010,
  recurrent 0.868 ± 0.008, wide 0.846 ± 0.017, default 0.719 ± 0.017,
  no randomisation 0.667 ± 0.017.
- Reading: memory recovers about three quarters of the gap between wide and
  privileged. Teacher-student distillation was dropped: it can at best match
  the teacher and recurrent is already within 0.007 of it.
- Tolerance sensitivity (`results/sensitivity.md`): ranking identical at 1x,
  1.5x and 2x the tolerances; at 0.5x and 0.75x recurrent passes privileged.

## 3. Onset track (2026-11-24): null result

- Question: is a motor fault that starts mid-walk (5 s) harder than the same
  fault from the start?
- Result: within about 0.012 of the static fault for every baseline, on both
  robots. Kept as a validity check; it shows the static ladder already covers
  sudden faults.

## 4. Compound track (2026-11-24)

- Question: do single-fault scores predict success under two faults at once?
- Setup: every axis pair except two motor axes, levels 2 and 3. Prediction
  from independence: `min(a, b, a * b / nominal)`.
- Result, Go1, compound / predicted / interaction: privileged 0.974 / 0.998 /
  -0.024; recurrent 0.976 / 0.999 / -0.023; wide 0.940 / 0.986 / -0.046;
  default 0.689 / 0.787 / -0.099; no randomisation 0.590 / 0.774 / -0.184.
- Reading: the interaction is negative for every policy. Worst pairs involve
  push with latency, payload or a weak calf.

## 5. Second robot, Unitree G1 (2026-11-24 to 2026-11-29)

- Decision: the G1 uses the identical `ladder_v1` levels so scores compare
  across robots; a pilot at 3,000 iterations showed the levels are informative
  on a biped without change. Motor axes map to hip joints, knees and ankles.
- Result, three seeds: privileged 0.808 ± 0.001, wide 0.689 ± 0.038, default
  0.561 ± 0.026, no randomisation 0.000.
- Failures reported, not tuned away: G4 fails on the ankle axis (a dead ankle
  still succeeds about 0.74), and the no-randomisation policy never tracks its
  command, so G3 passes trivially.
- Compound, G1: privileged 0.877 / 0.961 / -0.083; wide 0.704 / 0.762 /
  -0.059; default 0.382 / 0.494 / -0.111. The shortfall replicates; its
  ordering by policy strength (seen on Go1) does not.

## 6. One-axis-at-a-time training control (2026-11-29 to 2026-12-01)

- Question: is combined-fault exposure in training what narrows the compound
  shortfall? A "paired-fault" baseline was rejected because wide already
  combines faults; the informative control is the opposite one.
- Setup: baseline `single`, wide's ranges with one randomly chosen axis
  perturbed per episode.
- Result, Go1, five seeds: ladder 0.836 ± 0.009 (wide 0.846 ± 0.017);
  interaction -0.082 ± 0.012 (wide -0.046 ± 0.007). Largest gap: latency plus
  push, -0.41 against -0.13.
- Result, G1, three seeds: ladder 0.713 ± 0.004 (wide 0.689 ± 0.038);
  interaction -0.126 ± 0.010 (wide -0.059 ± 0.024).
- Reading: on both robots the control looks as good as or better than wide on
  the single-fault ladder and has about twice the compound shortfall. A
  single-axis benchmark cannot tell the two apart.

## 7. Paired episodes (2026-12-01)

- Question: is the aggregate shortfall new failures, or a net of failures and
  recoveries?
- Setup: every cell runs the same start states and commands. Emergent: success
  under each fault alone, failure under both. Compensated: the reverse.
  Repeat flip: outcome change between two runs of the same single-fault cell
  (MuJoCo Warp is not deterministic), the noise floor.
- Result, emergent / compensated / repeat flip. Go1: privileged 0.025 / 0.001
  / 0.000; recurrent 0.024 / 0.000 / 0.000; wide 0.051 / 0.006 / 0.003; single
  0.083 / 0.002 / 0.000; default 0.114 / 0.015 / 0.008; no randomisation 0.214
  / 0.020 / 0.014. G1: privileged 0.096 / 0.013 / 0.012; wide 0.103 / 0.043 /
  0.011; single 0.148 / 0.022 / 0.016; default 0.150 / 0.036 / 0.046.
- Reading: on Go1 the shortfall is almost entirely emergent failures, far
  above the noise. On G1 the aggregate hides cancellation.

## 8. Stacked faults (started 2026-12-02)

- Questions: does the shortfall grow with the number of faults and with
  severity? Do three or more faults cause failures that no pair reveals, so
  that pairwise testing is also insufficient?
- Setup (`faultladder.stack`, version v1, separate from the frozen ladder and
  the tracks): pairs at all five levels (18 pairs); sets of three, four and
  five axes at levels 2 and 3 (22, 13 and 3 sets), at most one motor axis per
  set because one motor event exists. 166 stacked cells plus the singles and
  nominal, matched episodes throughout.
- Prediction: independence generalised to k faults, each keeping a fraction
  `single / nominal` of nominal successes, capped by the weakest single.
- Episode-level measures: emergent and compensated against the singles, and
  against the pairs inside the set ("failures no pair shows").
- Status: code and tests done; pilot on Go1 wide seed 0 running.

## Prior work and what is claimed

- RoboGauge: locomotion robustness over terrain, payload, friction and delay;
  no actuator-fault ladder or compound protocol.
- FT-CPG, meta-RL joint-failure work, SG-CPG: method papers that test several
  faults at once with private protocols; none compares against a single-fault
  prediction.
- LIBERO-CTRL (arXiv 2609.15940, read in full 2026-12-02): six
  vision-language-action policies on LIBERO, six perturbation axes (camera,
  lighting, robot pose, sensor, actuation, language), three severities, 400
  matched configurations per level. It compares each axis alone with all six
  at once. Measures: `S_indep` (product of marginals), `S_conj` (paired
  conjunction), `S_sim`; the gap splits into dependence `S_conj - S_indep`
  and interaction `S_sim - S_conj`, and interaction into emergent-failure and
  compensated-success rates, which can cancel (up to 29% of states change
  outcome with no significant net difference). Intervals: cluster bootstrap
  over tasks; stochastic policies are re-evaluated as a noise control.
  Our paired measures are the same quantities. Its stated limitations are the
  two things added here: it "cannot attribute cross-policy differences to
  ... training procedures" (our one-axis-at-a-time control does), and its
  simultaneous condition "does not identify which lower-order perturbation
  combinations produce each transition" (the stacked sweep scores every pair
  inside each larger set). It has one embodiment and no actuator-strength
  faults; pairs and intermediate fault counts are not scored.
- Robust-Gymnasium, RobustRLlib: general perturbation frameworks.
- Agentic Benchmark Checklist (arXiv 2507.02825): benchmark validity for
  software agents; closest relative of the gates.
- Claim that survives: a frozen, gated actuator and dynamics ladder for legged
  locomotion on two robots; single-axis scores do not predict compound
  robustness; a training control isolates combined-fault exposure as the
  cause; episode-level evidence that the gap is new failures.

## Dead ends and things not done

- Onset track: null (section 3). Teacher-student: dropped (section 2).
- Paired-fault training baseline: redundant with wide (section 6).
- Non-PPO baseline: not done; rsl-rl ships PPO only.
- G1 no-randomisation at 5,000 iterations: never learned to track commands.
- No hardware, one simulator, PPO only, no locked-joint or sensor faults.
- An early release video showed only a failing policy; replaced by a
  three-panel comparison (no fault, fault, wide policy under the same fault).
