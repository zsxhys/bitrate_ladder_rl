# GIT_WORKFLOW.md

This repository uses `master` as the stable branch.

## Branch Roles

### `master`

`master` is the stable branch.

Rules:

- keep it runnable;
- keep it aligned with the fixed paper design;
- merge only reviewed, tested feature work;
- do not do active development directly on `master`.

### Feature Branches

Implementation work should use one dedicated `feat/<topic>` branch.

Current planned feature branches:

| Branch | Purpose |
|---|---|
| `feat/client-buffer-rebuffer-simulator` | Fix and verify client buffer, download time, and rebuffer simulation. |
| `feat/state-action-alignment` | Align state and action semantics with the paper design. |
| `feat/exhaustive-c125-baseline` | Add exhaustive 792-ladder oracle baseline. |
| `feat/reward-qoe-fairness` | Verify reward, QoE, fairness metrics, and sensitivity analysis. |
| `feat/evaluation-pipeline` | Standardize baseline evaluation and saved result outputs. |
| `feat/training-stability-logging` | Improve PPO training logs and collapse diagnostics. |
| `feat/real-data-integration` | Validate and integrate real traces, real chunk features, VMAF, and size data. |

Documentation-only branches may use `docs/<topic>`.

Analysis-only branches may use `analysis/<topic>`.

Release preparation may use `release/<topic>`.

## Single Branch Rule

Develop only one feature branch at a time.

- One active code branch means one active code-changing Codex thread.
- Other threads may inspect or document, but must not edit code.
- Do not split overlapping code changes across multiple branches.
- Finish, pause, or discard the current branch before starting another code
  branch.

## Starting A Feature

Before editing code:

1. Confirm the active thread in `CODEX_THREADS.md`.
2. Confirm the target branch.
3. Start from current `master` unless the user says otherwise.
4. Write a short implementation plan.
5. Keep scope limited to the branch purpose.

Do not create a branch, commit, push, or merge unless the user explicitly asks.

## Development Flow

Recommended flow for code work:

1. Read the relevant docs and code.
2. State the implementation plan.
3. Make the smallest coherent change.
4. Add or update focused tests.
5. Run lightweight tests.
6. Summarize changed files and verification results.
7. Wait for explicit user instruction before commit or push.

## Test Flow

Common lightweight checks:

```powershell
python -m unittest tests.test_synthetic_pipeline
```

For real chunk or sequential episode changes:

```powershell
python -m unittest tests.test_real_chunk_pipeline
```

For documentation-only changes:

- no training is needed;
- verify file existence and content if useful.

Do not run long PPO training jobs as a routine Git check.

## Commit Rules

Do not automatically commit.

When the user explicitly asks for a commit:

1. Show the changed files.
2. Confirm tests or checks run.
3. Use a focused commit message.
4. Commit only the intended files.

Suggested commit message style:

```text
docs: update project workflow documents
feat: add exhaustive ladder baseline
test: cover z top5 state alignment
fix: correct rebuffer accounting
```

## Push Rules

Do not automatically push.

Push only after the user explicitly asks for it.

Before pushing:

- confirm branch name;
- confirm tests;
- confirm no unrelated files are staged;
- summarize what will be pushed.

## Merge Rules

Merge into `master` only when the user explicitly instructs it.

Before merge:

- branch scope is complete;
- lightweight tests pass;
- documentation is updated if behavior changed;
- result claims are backed by saved output files;
- no unrelated changes are included.

After merge:

- keep `master` stable;
- record any remaining TODOs in documentation or issue notes.

## Forbidden Workflow Shortcuts

- Do not develop directly on `master`.
- Do not auto commit.
- Do not auto push.
- Do not auto merge.
- Do not mix multiple feature scopes in one branch.
- Do not run long training jobs just to satisfy a routine check.
- Do not claim paper-level performance from smoke tests.

