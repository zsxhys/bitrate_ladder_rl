# AGENTS.md

This file constrains future Codex development work in this repository.

## Project Positioning

This project is a paper-oriented PPO bitrate ladder generation experiment.
It is not a production streaming system.

The current goal is to keep a reproducible research prototype for server-side
bitrate ladder generation, client-side chunk simulation, and PPO-based policy
training/evaluation.

## Fixed Paper Design

Future changes must preserve the following design unless the user explicitly
confirms a paper-design change before implementation.

### Candidate Bitrates

The candidate bitrate set is fixed to 12 entries:

```text
250, 400, 600, 850, 1200, 1700, 2300, 3000, 3800, 4700, 5800, 7000
```

### State Space

The state dimension is fixed to 32:

```text
B(8) + H(12) + F(8) + V(4)
```

Where:

- `B(8)` is the bandwidth distribution feature from the history observation window.
- `H(12)` is the bitrate history distribution feature.
- `F(8)` is the network statistics feature from the history observation window:
  `[min, p10, p25, p50, p75, p90, max, std]`.
- `V(4)` is the video content feature.

Trace split semantics:

- `history_traces` are used only to construct `B(8)` and `F(8)`.
- `eval_traces` are used only for simulator reward evaluation.
- Default `history_window_samples` is `10`.
- Default `min_eval_samples` is `10`.

### Action Space

The action space is a 12-dimensional logits vector `Z`.

The environment internally applies Top-5 selection to `Z` to generate the final
bitrate ladder.

### Reward

The reward definition is fixed as:

```text
reward = mean(QoE_i) - lambda_f * std(QoE_i)
```

The default fairness coefficient is:

```text
lambda_f = 0.1
```

The per-client QoE definition is fixed as:

```text
QoE_i = VMAF_mean / 100 - 4.3 * rebuffer - smoothness / 100
```

Do not use `storage_cost` or `coverage_bonus` in the reward.

## Development Principles

- Modify one clear issue at a time.
- Explain the implementation plan before making changes.
- After making changes, list the changed files.
- After making changes, run the corresponding lightweight tests or checks.
- Do not perform broad refactors.
- Do not casually change the paper experiment design.
- Do not automatically run long training jobs.
- Do not change the paper definitions of reward, state, or action without prior
  user confirmation.
