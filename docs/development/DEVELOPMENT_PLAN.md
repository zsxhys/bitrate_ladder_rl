# DEVELOPMENT_PLAN.md

This document records the recommended follow-up development route for the
paper-oriented PPO bitrate ladder generation project.

The order below is intentional. Earlier phases fix the experimental meaning of
the simulator and state/action interface. Later phases improve evaluation,
logging, and real data support.

## Current Baseline

Current stable design assumptions:

- candidate bitrates: `250, 400, 600, 850, 1200, 1700, 2300, 3000, 3800, 4700, 5800, 7000`;
- state: `B(8) + H(12) + F(8) + V(4) = 32`;
- action: 12-dimensional logits `Z`, environment Top-5 to a 5-entry ladder;
- reward: `mean(QoE_i) - lambda_f * std(QoE_i)`;
- QoE: `VMAF_mean / 100 - alpha * rebuffer - beta * smoothness`;
- default coefficients: `alpha=4.3`, `beta=1.0`, `lambda_f=0.1`.

Known current limitations:

- `H(12)` is server-side ladder selection history, not client playback bitrate
  usage history.
- `F(8)` is computed from history traces, not a true future predictor.
- The main `Z -> Top-5` path does not enforce spacing or coverage constraints.
- Real chunk sequential mode needs careful verification of real per-bitrate
  chunk size usage. Current inspected code still uses dummy chunk sizes in the
  sequential `VideoProfile`; mark real size integration as TODO unless verified
  by implementation and tests.
- Existing results are not enough to claim that PPO outperforms all fixed
  baselines.

## P0: Client Buffer / Rebuffer Simulator

Goal: make the client playback simulator trustworthy enough for paper
experiments.

Scope:

- Verify download time calculation from chunk size and throughput.
- Verify buffer update order:
  download, rebuffer, buffer drain, chunk playback, buffer cap.
- Make initial buffer assumptions explicit.
- Decide whether all clients start from the same buffer or from a distribution.
- Ensure real chunk mode uses actual `size_by_bitrate` if that data is part of
  the experiment.
- Keep MPC ABR behavior documented separately from the environment reward.

Required checks:

- Fixed ladder simulation on deterministic traces.
- Low bitrate ladder should usually reduce rebuffer under constrained bandwidth.
- High bitrate ladder should incur higher download time and rebuffer when
  bandwidth is low.
- Real chunk tests must fail if real size data is expected but not used.

Exit criteria:

- Simulator assumptions are documented.
- Tests cover buffer and rebuffer edge cases.
- The simulator can explain why a ladder gets a higher or lower reward.

## P1: State / Action Alignment

Goal: align the implemented state and action semantics with the paper text.

Scope:

- Keep state dimension fixed at 32.
- Clarify whether `H(12)` remains server-side ladder history or is changed to
  client playback bitrate usage history.
- Clarify whether `F(8)` remains history-window statistics or becomes a true
  prediction feature.
- Keep action as 12-dimensional `Z` plus Top-5 unless the user approves a paper
  design change.
- Preserve the fixed 12 candidate bitrates and ladder size 5.

Required checks:

- Observation shape remains 32.
- `B(8)` and `F(8)` do not use reward-evaluation future trace samples.
- `Z -> Top-5` behavior is deterministic for known logits.
- Tests explicitly document whether spacing and coverage are enforced.

Exit criteria:

- The paper method section can describe state/action without contradicting code.

## P2: Exhaustive `C(12,5)` Baseline

Goal: add a strong oracle-style comparison for the fixed 12-candidate, 5-ladder
action space.

Scope:

- Enumerate all `C(12,5) = 792` ladders.
- Evaluate each ladder under the same simulator and trace/video condition.
- Record the best ladder, best reward, and gap to PPO policy.
- Keep this as an evaluation baseline, not a training shortcut.

Required checks:

- Enumeration returns exactly 792 ladders.
- Each ladder is sorted and has length 5.
- Exhaustive evaluation reuses the same reward path as normal evaluation.

Exit criteria:

- Reports can compare `RL policy`, `fixed baselines`, `random ladder`, and
  `exhaustive oracle`.

## P3: Reward / QoE / Fairness

Goal: keep reward implementation aligned with the paper formula and make
fairness analysis explicit.

Scope:

- Keep current reward formula unless the user approves a design change.
- Verify `alpha`, `beta`, and `lambda_f` flow from config into runtime.
- Do not reintroduce `storage_cost` or `coverage_bonus` into the main reward.
- Add sensitivity analysis for `lambda_f`, and later for `alpha` and `beta`.
- Report `mean_qoe`, `std_qoe`, `rebuffer`, `smoothness`, and average VMAF.

Required checks:

- Changing `lambda_f` changes final reward when `std_qoe` is nonzero.
- QoE is finite under all baseline ladders.
- Reward output includes enough components to debug policy behavior.

Exit criteria:

- Reward can be explained from logged metrics without hidden terms.

## P4: Evaluation Pipeline

Goal: produce repeatable and comparable experiment outputs.

Scope:

- Standardize evaluation commands.
- Save JSON and CSV outputs for every evaluation run.
- Include fixed low, fixed mid, equal spaced, Pensieve-style, random, PPO, and
  exhaustive oracle when available.
- Separate synthetic, DeepLadder trace, and real chunk evaluations.
- Add multi-seed evaluation.

Required checks:

- Evaluation does not silently regenerate incompatible data.
- Evaluation loads the intended checkpoint.
- Output files include config, seed, trace source, video source, and branch.

Exit criteria:

- A table can be generated directly from saved outputs for group meetings or
  paper drafts.

## P5: Training Stability Logging

Goal: make PPO behavior inspectable without relying on long manual runs.

Scope:

- Log train reward, eval reward, entropy, value loss, policy loss, episode
  length, and selected ladders.
- Track ladder diversity.
- Track Top-5 logits margin.
- Track policy collapse symptoms and sensitivity to `B(8)`, `F(8)`, and
  `V(4)`.
- Track invalid or fallback actions if any compatibility path is used.
- Keep training smoke runs small by default.

Required checks:

- Logs are written consistently for synthetic and real chunk modes.
- No NaN or inf values in saved histories.
- Checkpoints record enough metadata to avoid hidden architecture mismatch.

Exit criteria:

- Policy collapse or lack of state sensitivity can be diagnosed from logs.
- Historical observations such as fixed conservative ladders or weak `F(8)`
  sensitivity can be reproduced or ruled out under a recorded config.

## P6: Real Data Integration

Goal: move from synthetic-only validation to controlled real data experiments.

Scope:

- Keep DeepLadder trace loading stable.
- Verify real video chunk profile format.
- Add or confirm chunk-level `features_v4`, `vmaf_by_bitrate`, and
  `size_by_bitrate`.
- Expand beyond the current small video set.
- Define train/test video split.
- TODO: decide whether future video features remain 4-dimensional SI/TI or move
  to a learned 16-dimensional feature.

Required checks:

- Real data loader validates all 12 candidate bitrates.
- Missing VMAF or size data fails early.
- Real data experiments report data scale and split.

Exit criteria:

- Real data results are clearly separated from synthetic prototype results.

## Non-Goals For Routine Development

- Do not run long training jobs unless explicitly requested.
- Do not change candidate bitrates casually.
- Do not change state, action, or reward definitions without explicit approval.
- Do not claim production readiness.
- Do not claim PPO is superior before baseline, oracle, and multi-seed evidence
  supports it.

