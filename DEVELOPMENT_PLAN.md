# DEVELOPMENT_PLAN.md

This file records the recommended follow-up development order for the PPO
bitrate ladder generation project.

## Phase 1: Align Documentation and Code Terminology

Goal: identify stale descriptions before editing documentation text.

Tasks:

- Check `README.md`, `CODE_GUIDE.md`, and `CLAUDE.md` for old descriptions of
  the state space.
- Check the same documents for old descriptions of the action space.
- Check the same documents for old descriptions of the reward formula.
- Produce a checklist of exact sections that need updates.
- Do not directly edit the documentation body in this phase.

Expected output:

- A concise list of stale or conflicting documentation passages.
- A minimal documentation update proposal.

## Phase 2: Reward and QoE Parameter Consistency Check

Goal: verify whether the configured reward and simulator QoE parameters match
the fixed paper design.

Tasks:

- Check whether QoE calculation in the simulator contains hardcoded values.
- Check whether `configs/default.yaml` values for `alpha`, `beta`, and
  `lambda_f` actually affect runtime behavior.
- Identify any mismatch between environment reward configuration and simulator
  QoE calculation.
- Propose the smallest code change needed to make parameters consistent.

Expected output:

- A list of hardcoded reward/QoE parameters.
- A minimal implementation proposal.

## Phase 3: Action Space Legality Check

Goal: decide whether the `Z + Top-5` path must enforce ladder constraints.

Tasks:

- Check whether `min_spacing_kbps` is enforced when the environment receives
  the 12-dimensional logits vector `Z`.
- Check whether `min_coverage_kbps` is enforced in the same path.
- Decide whether the paper design requires these constraints for Top-5 output.
- If enforcement is required, propose the smallest implementation approach.
- Do not directly modify the action logic in this phase.

Expected output:

- A clear recommendation: keep unconstrained Top-5 or enforce constraints.
- A minimal implementation proposal if constraints are required.

## Phase 4: State Space Semantics Check

Goal: verify whether `H(12)` and `F(8)` represent valid observable features.

Tasks:

- Check whether current `H(12)` semantics are reasonable for the paper design.
- Check whether current `F(8)` uses only the history observation window and does
  not leak unavailable playback-window data.
- Provide a "keep current behavior" option with its assumptions.
- Provide a "correct to observable features" option with the smallest likely
  code changes.

Expected output:

- A comparison of both options.
- A recommendation for the next implementation step.

## Phase 5: Unified Configuration Entry

Goal: make runtime configuration behavior explicit and consistent.

Tasks:

- Check whether `main.py` uses `configs/default.yaml` consistently.
- Check whether `experiments/*.py` use `configs/default.yaml` consistently.
- Identify all places where defaults diverge from the fixed paper design or
  from `configs/default.yaml`.
- Propose the smallest configuration-loading change.

Expected output:

- A list of inconsistent config paths or defaults.
- A minimal implementation proposal.

## Phase 6: Tests and Experiment Verification

Goal: verify behavior with lightweight tests only.

Tasks:

- Add or adjust focused unit tests for changed behavior.
- Prefer small deterministic tests over training-based assertions.
- Run only lightweight test commands.
- Do not run full training jobs as part of routine verification.

Expected output:

- A list of tests added or adjusted.
- The exact lightweight commands run.
- A short verification result summary.
