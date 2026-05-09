# CODEX_THREADS.md

This document records the intended use of 10 Codex threads for this project.

## Global Rule

Only one code-changing development thread may edit code at a time.

All other threads may read, review, plan, or update documentation only. If a
thread is marked as code-allowed, that permission applies only when the user
has made it the active single development thread.

Do not automatically commit or push from any thread.

## Thread Table

| Thread | Purpose | Task Boundary | Code Changes | Git Branch |
|---|---|---|---|---|
| 01 | Project documentation and rules | Maintain `AGENTS.md`, roadmap, Git workflow, paper alignment notes, and meeting-facing summaries. No implementation changes. | No | `docs/project-documentation` |
| 02 | Client buffer / rebuffer simulator | Fix and test download time, buffer evolution, rebuffer accounting, initial buffer assumptions, and real chunk size usage. | Yes, only when active | `feat/client-buffer-rebuffer-simulator` |
| 03 | State / action alignment | Align `B/H/F/V` semantics, `Z -> Top-5` behavior, trace split, and tests with the paper design. | Yes, only when active | `feat/state-action-alignment` |
| 04 | Exhaustive `C(12,5)` baseline | Add 792-ladder enumeration and oracle evaluation, using the same reward path as normal evaluation. | Yes, only when active | `feat/exhaustive-c125-baseline` |
| 05 | Reward / QoE / fairness | Verify QoE coefficients, fairness coefficient, metric reporting, and sensitivity analysis without changing the main reward unless approved. | Yes, only when active | `feat/reward-qoe-fairness` |
| 06 | Evaluation pipeline | Standardize evaluation commands, saved outputs, multi-seed summaries, and baseline comparison tables. | Yes, only when active | `feat/evaluation-pipeline` |
| 07 | Training stability logging | Improve PPO logging, checkpoint metadata, ladder diversity metrics, entropy diagnostics, and collapse analysis. | Yes, only when active | `feat/training-stability-logging` |
| 08 | Real data integration | Validate DeepLadder traces, real video chunk profiles, VMAF data, size data, train/test splits, and data scale reporting. | Yes, only when active | `feat/real-data-integration` |
| 09 | Experiment review and paper reporting | Read result files, produce tables, identify missing evidence, and draft paper or group-meeting summaries. | No, except docs by request | `analysis/experiment-reporting` |
| 10 | Stabilization and merge preparation | Review branch scope, run lightweight tests, prepare merge notes, and identify release blockers. | No feature code | `release/master-stabilization` |

## Thread Boundaries

### Thread 01: Project Documentation And Rules

Allowed:

- Markdown documentation.
- TODO lists.
- branch and thread maps.
- paper alignment summaries.

Not allowed:

- editing `src/`, `experiments/`, or `tests/`;
- changing implementation behavior.

### Thread 02: Client Buffer / Rebuffer Simulator

Allowed:

- `src/simulator/`;
- focused environment integration needed to pass real size and VMAF data;
- simulator-specific tests.

Not allowed:

- changing PPO update logic;
- changing state/action definitions except for data required by the simulator.

### Thread 03: State / Action Alignment

Allowed:

- observation construction;
- action interpretation;
- trace split tests;
- documentation comments near state/action behavior.

Not allowed:

- changing reward formula;
- adding new data pipelines.

### Thread 04: Exhaustive Baseline

Allowed:

- baseline enumeration helper;
- evaluation script integration;
- tests for `C(12,5)` count and reward path reuse.

Not allowed:

- using oracle labels for PPO training unless separately approved.

### Thread 05: Reward / QoE / Fairness

Allowed:

- reward configuration flow;
- metric reporting;
- sensitivity experiment scripts.

Not allowed:

- adding `storage_cost` or `coverage_bonus` to the main reward;
- changing the reward formula without user approval.

### Thread 06: Evaluation Pipeline

Allowed:

- evaluation scripts;
- result serialization;
- summary CSV/JSON generation.

Not allowed:

- changing model architecture or training algorithm.

### Thread 07: Training Stability Logging

Allowed:

- training logs;
- checkpoint metadata;
- diagnostics for entropy, logits, and ladder diversity.

Not allowed:

- changing the simulator or reward semantics unless a bug makes logging
  impossible.

### Thread 08: Real Data Integration

Allowed:

- real trace and real chunk loaders;
- validation of VMAF and size fields;
- real data tests.

Not allowed:

- claiming real data performance improvements without saved evidence.

### Thread 09: Experiment Review And Paper Reporting

Allowed:

- reading `results/`;
- drafting reports;
- identifying missing experiments.

Not allowed:

- modifying implementation code.

### Thread 10: Stabilization And Merge Preparation

Allowed:

- checking branch status;
- running lightweight tests;
- drafting merge notes.

Not allowed:

- implementing new features.

## Active Thread Record

Update this section manually when the user starts a new code-changing thread.

```text
active_code_thread: TODO
active_branch: TODO
started_at: TODO
scope: TODO
```

