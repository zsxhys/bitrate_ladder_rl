"""Compare trained dynamic ladders against simple synthetic baselines."""

from __future__ import annotations

# 
# 这个脚本用于比较动态 RL ladder 与多个固定基线 ladder 的表现差异。

import argparse
import json
from pathlib import Path
import sys
from typing import Dict, List

import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
CONFIG = ROOT / "configs" / "default.yaml"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from src.data.network_traces import SyntheticTraceGenerator, load_deepladder_traces, load_traces
from src.environment.streaming_env import LadderSelectionEnv
from src.features.video_extractor import (
    DEFAULT_BITRATE_CANDIDATES,
    SyntheticVideoProfileGenerator,
    load_video_profiles,
)
from src.models.actor_critic import ActorCriticNetwork


DEFAULT_DEEPLADDER_TRACE_DIR = ROOT / "data" / "network_traces"


def _load_config(config_path: Path) -> dict:
    """加载 YAML 配置文件。"""
    if not config_path.exists():
        return {}
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def build_experiment_env(
    traces,
    videos,
    num_clients: int,
    seed: int,
    config: dict | None = None,
) -> LadderSelectionEnv:
    """按实验入口配置构造 LadderSelectionEnv。"""
    config = config if config is not None else _load_config(CONFIG)
    return LadderSelectionEnv(
        traces=traces,
        video_profiles=videos,
        candidate_bitrates=DEFAULT_BITRATE_CANDIDATES,
        num_clients=num_clients,
        seed=seed,
        reward_config=config.get("reward", {}),
    )


def parse_args() -> argparse.Namespace:
    """解析评估脚本参数。"""
    parser = argparse.ArgumentParser(description="Evaluate dynamic ladder versus fixed baselines")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-traces", type=int, default=64)
    parser.add_argument("--num-videos", type=int, default=24)
    parser.add_argument("--num-clients", type=int, default=16)
    parser.add_argument("--episodes", type=int, default=12)
    parser.add_argument("--model", type=str, default=str(ROOT / "results" / "synthetic_ppo.pt"))
    parser.add_argument("--data-root", type=str, default=str(ROOT / "data" / "synthetic"))
    parser.add_argument("--trace-source", choices=["synthetic", "deepladder"], default="synthetic")
    parser.add_argument("--trace-dir", type=str, default=str(DEFAULT_DEEPLADDER_TRACE_DIR))
    parser.add_argument("--trace-split", choices=["train", "test"], default="test")
    parser.add_argument("--regenerate-data", action="store_true")
    return parser.parse_args()


def rollout_dynamic(env: LadderSelectionEnv, model: ActorCriticNetwork, episodes: int) -> Dict[str, float]:
    """使用训练好的策略网络评估动态 ladder（新论文方案 Z→Top-5）。"""
    rewards, qoes = [], []
    for _ in range(episodes):
        state = env.reset()
        while True:
            Z, action, _, _ = model.act(
                state["observation"],
                state["action_mask"],
                candidate_bitrates=env.candidate_bitrates,
                ladder_size=env.ladder_size,
                min_spacing_kbps=env.min_spacing_kbps,
                deterministic=True,
            )
            state, reward, done, info = env.step(Z)
            if done:
                rewards.append(float(reward))
                qoes.append(float(info["aggregate_metrics"].mean_qoe))
                break
    return {"mean_reward": float(sum(rewards) / len(rewards)), "mean_qoe": float(sum(qoes) / len(qoes))}


def rollout_fixed(env: LadderSelectionEnv, ladder: List[int], episodes: int) -> Dict[str, float]:
    """在固定 ladder 条件下评估多个 episode。"""
    rewards, qoes = [], []
    for _ in range(episodes):
        env.reset()
        evaluation = env.evaluate_ladder(ladder)
        rewards.append(evaluation.reward)
        qoes.append(evaluation.metrics.mean_qoe)
    return {"mean_reward": float(sum(rewards) / len(rewards)), "mean_qoe": float(sum(qoes) / len(qoes))}


def main() -> None:
    """评估主流程。"""
    args = parse_args()
    config = _load_config(CONFIG)
    data_root = Path(args.data_root)
    synthetic_trace_dir = data_root / "traces"
    video_dir = data_root / "video_profiles"

    if args.trace_source == "synthetic":
        if args.regenerate_data or not list(synthetic_trace_dir.glob("*.npz")):
            SyntheticTraceGenerator(seed=args.seed).generate_and_save_batch(
                output_dir=synthetic_trace_dir,
                num_traces=args.num_traces,
            )
        traces = load_traces(synthetic_trace_dir)
    else:
        traces = load_deepladder_traces(Path(args.trace_dir), split=args.trace_split)

    if args.regenerate_data or not list(video_dir.glob("*.npz")):
        SyntheticVideoProfileGenerator(seed=args.seed).generate_and_save_batch(
            output_dir=video_dir,
            num_videos=args.num_videos,
            bitrate_candidates=DEFAULT_BITRATE_CANDIDATES,
        )
    videos = load_video_profiles(video_dir)
    env = build_experiment_env(
        traces=traces,
        videos=videos,
        num_clients=args.num_clients,
        seed=args.seed,
        config=config,
    )

    hidden_dims = config.get("model", {}).get("hidden_dims", [256, 128])
    model = ActorCriticNetwork(
        state_dim=env.observation_dim,
        action_dim=env.action_dim,
        hidden_dims=hidden_dims,
    )
    model_path = Path(args.model)
    if model_path.exists():
        try:
            model.load(str(model_path))
        except RuntimeError as exc:
            print(
                json.dumps(
                    {
                        "warning": "model_load_failed",
                        "model_path": str(model_path),
                        "reason": str(exc),
                        "fallback": "using randomly initialized model",
                    }
                )
            )

    # 输出动态策略、固定 ladder 和随机 ladder 的对比结果。
    results = {
        "data_root": str(data_root),
        "trace_source": args.trace_source,
        "trace_split": args.trace_split,
        "dynamic_rl": rollout_dynamic(env, model, args.episodes),
        "fixed_pensieve_style": rollout_fixed(env, env.build_pensieve_style_ladder(), args.episodes),
        "fixed_equal_spaced": rollout_fixed(env, env.build_equal_spaced_ladder(), args.episodes),
        "random_ladder": rollout_fixed(env, env.sample_random_ladder(), args.episodes),
    }
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
