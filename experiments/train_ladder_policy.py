"""Train the synthetic ladder policy with PPO."""

from __future__ import annotations

# 
# 这个脚本是训练实验入口，用于准备模拟数据并执行 PPO 训练。

import argparse
import json
from pathlib import Path
import sys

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
from src.training.ppo_trainer import PPOTrainer


DEFAULT_DEEPLADDER_TRACE_DIR = ROOT / "data" / "network_traces"


def _load_config(config_path: Path = CONFIG) -> dict:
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
    config = config if config is not None else _load_config()
    return LadderSelectionEnv(
        traces=traces,
        video_profiles=videos,
        candidate_bitrates=DEFAULT_BITRATE_CANDIDATES,
        num_clients=num_clients,
        seed=seed,
        reward_config=config.get("reward", {}),
    )


def parse_args() -> argparse.Namespace:
    """解析训练脚本参数。"""
    parser = argparse.ArgumentParser(description="Train synthetic ladder policy")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--updates", type=int, default=40)
    parser.add_argument("--episodes-per-update", type=int, default=12)
    parser.add_argument("--num-traces", type=int, default=64)
    parser.add_argument("--num-videos", type=int, default=24)
    parser.add_argument("--num-clients", type=int, default=16)
    parser.add_argument("--output", type=str, default=str(ROOT / "results" / "synthetic_ppo.pt"))
    parser.add_argument("--plot-dir", type=str, default=str(ROOT / "results" / "plots"))
    parser.add_argument("--data-root", type=str, default=str(ROOT / "data" / "synthetic"))
    parser.add_argument("--trace-source", choices=["synthetic", "deepladder"], default="synthetic")
    parser.add_argument("--trace-dir", type=str, default=str(DEFAULT_DEEPLADDER_TRACE_DIR))
    parser.add_argument("--trace-split", choices=["train", "test"], default="train")
    parser.add_argument("--regenerate-data", action="store_true")
    return parser.parse_args()


def main() -> None:
    """训练主流程。"""
    args = parse_args()
    config = _load_config()
    data_root = Path(args.data_root)
    synthetic_trace_dir = data_root / "traces"
    video_dir = data_root / "video_profiles"

    # 轨迹来源既可以使用 synthetic，也可以直接读取 DeepLadder 的真实轨迹文本。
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
    model = ActorCriticNetwork(state_dim=env.observation_dim, action_dim=env.action_dim)
    trainer = PPOTrainer(env=env, model=model)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # 执行 PPO 训练，并保存效果最好的模型。
    history = trainer.train(
        num_updates=args.updates,
        episodes_per_update=args.episodes_per_update,
        save_path=str(output_path),
    )
    plot_prefix = f"{args.trace_source}_{args.trace_split}"
    plot_paths = trainer.save_training_artifacts(
        history=history,
        output_dir=Path(args.plot_dir),
        prefix=plot_prefix,
    )
    print(
        json.dumps(
            {
                "saved_model": str(output_path),
                "data_root": str(data_root),
                "trace_source": args.trace_source,
                "trace_split": args.trace_split,
                "history": history,
                "plot_dir": str(Path(args.plot_dir)),
                "plot_files": plot_paths,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
