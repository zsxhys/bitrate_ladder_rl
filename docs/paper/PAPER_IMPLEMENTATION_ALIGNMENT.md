# PAPER_IMPLEMENTATION_ALIGNMENT.md

This document aligns the paper proposal with the current code implementation.
It intentionally separates completed behavior from TODOs.

## Summary

The paper proposal describes a server-side DRL method that generates a bitrate
ladder from user network information, bitrate history, network prediction, and
video content features. The client then runs ABR inside this ladder, and the
server policy is trained from multi-client QoE.

Current code implements a runnable research prototype, but not every paper idea
is complete. The safest current description is:

> The project implements a PPO-based server-side bitrate ladder generation
> prototype. The policy observes a 32-dimensional state, outputs 12 logits over
> fixed candidate bitrates, and the environment converts them into a Top-5
> ladder. A chunk-level client simulator evaluates the ladder and returns
> `mean(QoE) - lambda_f * std(QoE)` as reward.

Do not claim production readiness or full paper completion.

## Research Positioning

This project is different from Pensieve-style client-side ABR. Pensieve decides
the bitrate for the next chunk at the client side. This project studies a
server-side decision: generate a compact bitrate ladder, then let the client
ABR choose chunk-level bitrates inside that ladder.

The implementation should therefore be evaluated as a server-side ladder
generation prototype, not as a replacement for client ABR.

## State Alignment

Paper target:

```text
S = [B(8), H(12), F(8), V(4)]
```

Current implementation:

| Component | Paper Meaning | Current Code Meaning | Alignment |
|---|---|---|---|
| `B(8)` | user bandwidth distribution | history-window bandwidth distribution via log binning | Mostly aligned |
| `H(12)` | historical bitrate usage statistics, originally described as client selected bitrate frequency | server-side ladder selection history distribution | Partially aligned |
| `F(8)` | future network prediction statistics | history-window network statistics `[min, p10, p25, p50, p75, p90, max, std]` | Partially aligned |
| `V(4)` | video content features, initial SI/TI-style features | synthetic video feature or current chunk `features_v4` in sequential mode | Mostly aligned |

Current safeguards:

- `history_traces` build `B(8)` and `F(8)`.
- `eval_traces` are used for reward evaluation.
- This reduces future-information leakage in the one-shot setting.

Recent must-do:

- Decide whether `H(12)` should remain server ladder history or become client
  playback bitrate usage.
- Keep the current `F(8)` as history statistics, or implement a true predictor.
- Update paper text to avoid calling current `F(8)` future prediction unless
  prediction is implemented.

Later:

- Consider richer video features such as learned 16-dimensional features only
  after the 4-dimensional path is stable.

## Action Alignment

Paper target:

```text
Z = [z1, z2, ..., z12]
A_final = Top-5(Z)
```

Current implementation:

- `ActorCriticNetwork` outputs 12 logits.
- Environment accepts 12-dimensional `Z`.
- Environment selects Top-5 indices and maps them to fixed candidate bitrates.
- The final ladder has 5 entries.

Alignment:

- The main action design is aligned with the paper proposal.

Current gap:

- The main `Z -> Top-5` path does not enforce spacing or coverage constraints.
- Legacy constrained helpers and random baselines may still use spacing or
  coverage logic.

Recent must-do:

- Keep tests that lock the current pure Top-5 behavior.
- Make documentation clear that spacing and coverage are not main-policy
  constraints.

Later:

- Variable ladder length `K` can be considered only as a new paper design
  change.

## Reward Alignment

Paper target:

```text
QoE_i = VMAF_mean / 100 - alpha * rebuffer - beta * smoothness
reward = mean(QoE_i) - lambda_f * std(QoE_i)
```

Current implementation:

- `ChunkLevelSimulator` computes per-client QoE.
- `LadderSelectionEnv` computes reward as `mean_qoe - lambda_f * std_qoe`.
- `alpha`, `beta`, and `lambda_f` are configurable in the current design path.
- Synthetic video quality comes from the `VideoProfile` VMAF data. Real chunk
  sequential mode can override quality with chunk-level `vmaf_by_bitrate`.

Alignment:

- The main reward is aligned with the fixed paper formula.

Current gaps and cautions:

- Do not reintroduce `storage_cost` or `coverage_bonus` into the main reward.
- The MPC ABR internal scoring function has its own heuristic weights. That is
  client behavior, not the server reward formula. TODO: document or parameterize
  it if experiments rely on it.

Recent must-do:

- Verify all scripts use the same reward configuration.
- Report reward components in evaluation outputs.

Later:

- Run sensitivity analysis for `lambda_f`, `alpha`, and `beta`.

## Simulator Alignment

Paper target:

- client downloads chunks under network traces;
- client runs ABR inside the server-generated ladder;
- simulator records bitrate choice, VMAF, rebuffer, smoothness, and QoE;
- multiple clients are aggregated for reward and fairness.

Current implementation:

- `ChunkLevelSimulator` simulates chunk downloads, buffer evolution, rebuffer,
  bitrate history, quality history, smoothness, and QoE.
- `MPCABR` is the current lightweight client ABR.
- `simulate_multi_client()` aggregates multiple clients.
- Sequential mode exists for real chunk style episodes.

Current gaps:

- Initial client buffer assumptions need to be explicit.
- Per-client heterogeneous initial buffers are not clearly modeled.
- Real chunk sequential mode must be checked carefully. Current inspected code
  creates a dummy `VideoProfile` with constant `100` byte chunk sizes, and
  `ChunkProfileLoader` loads `vmaf_by_bitrate` but not `size_by_bitrate`.
- If real chunk size is required by the experiment, loading and passing
  `size_by_bitrate` into download time is a recent must-do.

Recent must-do:

- Fix or verify client buffer and rebuffer accounting.
- Add deterministic simulator tests.
- Add tests that distinguish low, mid, and high ladders under constrained
  bandwidth.
- Add real size validation if real chunk experiments are used.

Later:

- Add additional client ABR baselines such as BOLA or RobustMPC.
- Consider Mahimahi or player-level validation only after Python simulator
  behavior is stable.

## Baseline Alignment

Paper target:

- compare PPO ladder generation with fixed and heuristic baselines;
- add exhaustive `C(12,5)` comparison as an oracle-style upper bound.

Current implementation:

- Existing evaluation code includes dynamic RL, fixed Pensieve-style, fixed
  equal-spaced, and random ladder baselines.
- Some real chunk result files exist, but they should not be treated as final
  paper evidence without confirming code state, config, and reproducibility.

Current gaps:

- Exhaustive `C(12,5) = 792` baseline is not established as a standard
  evaluation output.
- Multi-seed baseline comparison is incomplete.
- Baseline outputs need consistent JSON/CSV schema.

Recent must-do:

- Implement exhaustive oracle evaluation.
- Standardize fixed ladder names and metrics.
- Report gap between PPO and oracle, not only PPO vs fixed ladder.

Later:

- Add more client ABR algorithms after the current MPC path is stable.

## Evaluation Alignment

Paper target:

- evaluate under controlled network and video settings;
- report QoE, fairness, rebuffer, smoothness, and quality;
- compare across baselines and seeds.

Current implementation:

- Training and evaluation scripts exist.
- Synthetic one-shot tests exist.
- Real chunk sequential tests exist.
- Result artifacts exist under `results/`.

Current gaps:

- Need a single evaluation pipeline that records config, seed, trace source,
  video source, checkpoint, branch, and metrics.
- Need multi-seed reporting.
- Need clear separation between synthetic, DeepLadder trace, and real chunk
  experiments.
- Need avoid claiming paper-level performance from smoke tests.
- Historical notes reported policy collapse and weak sensitivity to `F(8)`.
  Treat those as diagnostics to re-check with current code, not as final paper
  conclusions.

Recent must-do:

- Create repeatable evaluation commands and saved output format.
- Add exhaustive baseline output.
- Add summary tables for group meetings.

Later:

- Expand real video data scale.
- Define train/test video split.
- Add network stress groups such as easy, medium, hard, and mixed.

## Immediate Priority List

1. Client buffer / rebuffer simulator.
2. State/action alignment.
3. Exhaustive `C(12,5)` baseline.
4. Reward / QoE / fairness checks.
5. Evaluation pipeline.
6. Training stability logging.
7. Real data integration.

## Claims Allowed Now

Safe claims:

- The project has a runnable PPO bitrate ladder research prototype.
- The main policy path uses 12 logits and Top-5 ladder generation.
- The current reward optimizes multi-client mean QoE with a fairness penalty.
- Synthetic one-shot and real chunk sequential code paths exist.
- Several components still need alignment before paper-level conclusions.

Unsafe claims:

- PPO has proven superior to all baselines.
- Current `H(12)` is client playback bitrate history.
- Current `F(8)` is true future network prediction.
- The main policy enforces spacing or coverage constraints.
- Real chunk download time definitely uses real per-bitrate segment size unless
  implementation and tests confirm it.

