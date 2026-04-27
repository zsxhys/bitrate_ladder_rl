# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

A Python research prototype for server-side **bitrate ladder optimization** using deep reinforcement learning (PPO). The agent learns to select which bitrates to encode a video at (the "ladder") to maximize Quality of Experience (QoE) across a population of simulated clients with diverse network conditions.

## Commands

**Install dependencies:**
```bash
pip install -r requirements.txt
```

**Generate synthetic training data:**
```bash
python main.py --mode generate-data --num-traces 32 --num-videos 12
python main.py --mode generate-data --regenerate-data  # force regenerate
```

**Train the PPO model:**
```bash
python main.py --mode train --updates 30 --episodes-per-update 12
# Saves checkpoint to results/synthetic_ppo.pt
```

**Evaluate / demo:**
```bash
python main.py --mode evaluate
python main.py --mode demo
```

**Run tests:**
```bash
python -m unittest tests.test_synthetic_pipeline
```

**Standalone experiments:**
```bash
python experiments/train_ladder_policy.py
python experiments/evaluate_dynamic_vs_fixed.py
python experiments/ablation_synthetic_settings.py
```

**Key CLI flags:** `--trace-source {synthetic,deepladder}`, `--num-clients N`, `--seed N`, `--trace-split {auto,train,test}`

## Architecture

The system is a single-step episodic RL pipeline:

```
Synthetic Traces + Video Profiles → LadderSelectionEnv → PPOTrainer → reward
                                            ↑
                              ChunkLevelSimulator + MPCABR
```

### Data Layer (`src/data/`, `src/features/`)
- `SyntheticTraceGenerator` produces 5 network profiles (low_stable, medium_variable, high_stable, bursty, periodic). Real DeepLadder traces load via `load_deepladder_traces()`.
- `SyntheticVideoProfileGenerator` generates `chunk_sizes[bitrate][chunk]` and `vmaf[bitrate][chunk]` arrays with monotonicity constraints. Data serialized as `.npz` in `data/synthetic/`.
- `LogarithmicBandwidthBinner` converts bandwidth samples to a 6-bin log-scale distribution used in the state vector.

### Environment (`src/environment/streaming_env.py`)
- `LadderSelectionEnv` — **single-step episodes**: `reset()` draws a video + N client traces; `step(action)` receives all 5 ladder bitrate indices at once, validates them, runs the simulator, returns reward and `done=True`.
- **State vector** (~19-dim): `[bandwidth_dist(6) | throughput_summary(4) | prev_ladder_normalized(5) | video_feature(4)]`
- **Constraints on action**: strictly increasing bitrates, `min_spacing_kbps=200`, `min_coverage_kbps=1200`
- **Reward**: `mean_qoe - 0.1*std_qoe - 0.05*storage_cost + coverage_bonus`

### Simulator (`src/simulator/chunk_simulator.py`)
- `MPCABR` — lightweight MPC ABR controller using harmonic-mean bandwidth prediction. Scores bitrates on quality gain, rebuffer penalty (4.3×), smoothness penalty (0.8×).
- `ChunkLevelSimulator` — simulates chunk-by-chunk download and buffer evolution per client session.

### Model (`src/models/actor_critic.py`)
- `ActorCriticNetwork` — shared Tanh backbone with separate policy and value heads.
- **Autoregressive action**: `act()` iteratively selects each of the 5 ladder rungs using constraint masks over shared logits (single forward pass, step-by-step masking).
- `evaluate_actions()` computes joint log-prob as the sum of per-step log-probs for PPO updates.

### Training (`src/training/ppo_trainer.py`)
- `PPOTrainer` — standard PPO: GAE (γ=0.99, λ=0.95), clip_ratio=0.2, entropy_coef=0.01, Adam lr=3e-4, 4 update epochs per batch.
- `A3CTrainer` is a thin alias for `PPOTrainer`.
- Saves best checkpoint by eval reward; writes training history as JSON + matplotlib PNG to `results/plots/`.

## Important Notes

- **Config files are not wired**: `configs/*.yaml` are reference documentation only. Hyperparameters are hardcoded in the trainer and passed via CLI — editing the YAML files has no effect at runtime.
- **Placeholders**: `src/abr_algorithms/`, `src/server/`, `src/utils/` are empty reserved directories.
- **Real data path**: DeepLadder traces must be placed in `data/network_traces/train/` and `data/network_traces/test/` as two-column CSV files before using `--trace-source deepladder`.
- The test suite covers trace generation, video profile monotonicity, save/load, simulation, env step, reward aggregation, and a PPO smoke test (7 tests total).
