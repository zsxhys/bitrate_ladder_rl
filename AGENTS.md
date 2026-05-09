# AGENTS.md

This file defines the operating rules for future Codex work in this
repository.

## Project Positioning

This repository is a paper-oriented PPO bitrate ladder generation experiment.
It is not a production streaming system.

The current goal is to keep a reproducible research prototype for:

- server-side bitrate ladder generation;
- client-side chunk download, buffer, and rebuffer simulation;
- QoE, fairness, and baseline evaluation;
- PPO-based policy training and evaluation.

Do not describe unfinished research ideas as completed implementation.
When a behavior is unclear or not verified, write `TODO` in documentation or
ask the user before changing code.

## Fixed Paper Design

Preserve the following design unless the user explicitly confirms a paper
design change before implementation.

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

Current implementation semantics:

- `B(8)` is the bandwidth distribution feature from the history observation
  window.
- `H(12)` is the server-side ladder selection history distribution over the
  fixed 12 candidate bitrates. It is not the client's chunk-level playback
  bitrate history in the current implementation.
- `F(8)` is the network statistics feature from the history observation window:
  `[min, p10, p25, p50, p75, p90, max, std]`.
- `V(4)` is the video content feature.

Trace split semantics:

- `history_traces` are used only to construct `B(8)` and `F(8)`.
- `eval_traces` are used only for simulator reward evaluation.
- Default `history_window_samples` is `10`.
- Default `min_eval_samples` is `10`.

The original paper proposal mentions client bitrate usage history and future
network prediction. Those are not fully implemented in the current main path.
Treat them as alignment TODOs unless a task explicitly implements them.

### Action Space

The action space is a 12-dimensional logits vector `Z`.

The environment internally applies Top-5 selection to `Z` to generate the final
5-entry bitrate ladder.

The current main policy path is pure Top-5. Do not claim that it enforces
`min_spacing_kbps` or `min_coverage_kbps`. Those constraints belong only to
legacy constrained-action helpers, random baselines, or ablation logic unless a
future task explicitly changes the paper design.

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
QoE_i = VMAF_mean / 100 - alpha * rebuffer - beta * smoothness
```

The default QoE coefficients are:

```text
alpha = 4.3
beta = 1.0
```

Do not use `storage_cost` or `coverage_bonus` in the current reward.

## Development Constraints

- Modify one clear issue at a time.
- Explain the implementation plan before making changes.
- Do not perform broad refactors unless the user explicitly asks for them.
- Do not casually change paper definitions of state, action, reward, candidate
  bitrates, or ladder size.
- Do not automatically run long training jobs.
- Do not edit unrelated files.
- Do not overwrite user changes.
- Do not use generated experimental numbers as final paper results unless the
  run configuration and output files are clearly recorded.
- For documentation tasks, only edit the requested Markdown files unless the
  user asks for broader cleanup.

## Single Development Thread Rule

Only one code-changing development thread may be active at a time.

- If another Codex thread is already modifying code, this thread must not edit
  code.
- Non-code documentation, review, and planning threads may run in parallel only
  if they do not modify `src/`, `experiments/`, or `tests/`.
- Before changing code, identify the active thread and its Git branch in
  `docs/development/CODEX_THREADS.md`.
- If thread ownership is unclear, stop and ask the user before editing code.

## Test Requirements

After code changes, run the smallest relevant lightweight checks.

Recommended checks:

```powershell
python -m unittest tests.test_synthetic_pipeline
```

When changing real chunk or sequential episode behavior, also run:

```powershell
python -m unittest tests.test_real_chunk_pipeline
```

When changing only Markdown documentation, do not run training. A lightweight
file existence or content check is enough.

Do not run full PPO training as routine verification unless the user explicitly
asks for it.

## Git Rules

- `master` is the stable branch.
- Feature implementation work must happen on a dedicated branch, normally named
  `feat/<topic>`.
- Documentation-only work may use `docs/<topic>`.
- Use the branch listed for the active thread in
  `docs/development/CODEX_THREADS.md`.
- Develop only one feature branch at a time.
- Do not automatically commit.
- Do not automatically push.
- Commit only when the user explicitly asks for a commit.
- Push only when the user explicitly asks for a push.
- Never merge into `master` without explicit user instruction.

## Reporting Requirements

After making changes, summarize:

- files changed;
- what changed;
- tests or checks run;
- tests not run and why;
- any TODOs or uncertainty.

