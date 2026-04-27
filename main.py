#!/usr/bin/env python
"""Synthetic-data ladder optimization MVP entrypoint.

This script wires together the synthetic trace generator, synthetic video
profile generator, ladder-selection environment, PPO trainer, and the
lightweight train/evaluate/demo workflows used in the first project stage.
"""

from __future__ import annotations

# 
# 这个文件是整个项目的统一入口，负责数据生成、训练、评估和演示四种模式。
# 它把模拟数据生成器、环境、策略网络和 PPO 训练器串成一个完整的执行流程。

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from src.data.network_traces import SyntheticTraceGenerator, load_deepladder_traces, load_traces
from src.environment.streaming_env import LadderSelectionEnv
from src.features.video_extractor import (
    DEFAULT_BITRATE_CANDIDATES,
    RealVideoProfileGenerator,
    SyntheticVideoProfileGenerator,
    load_video_profiles,
    save_video_profiles,
)
from src.models.actor_critic import ActorCriticNetwork
from src.training.ppo_trainer import PPOTrainer


DEFAULT_DEEPLADDER_TRACE_DIR = ROOT / "data" / "network_traces"


def resolve_trace_split(mode: str, trace_split: str) -> str | None:
    """根据运行模式推断应使用的轨迹划分。"""
    if trace_split != "auto":
        return trace_split
    if mode in {"train", "generate-data"}:
        return "train"
    return "test"


def prepare_data(
    seed: int,
    num_traces: int,
    num_videos: int,
    data_root: Path,
    trace_source: str = "synthetic",
    video_source: str = "synthetic",
    external_trace_dir: Path | None = None,
    trace_split: str | None = None,
    regenerate: bool = False,
    video_server_dir: Path | None = None,
) -> tuple[list, list]:
    """准备训练所需的数据。

    当前支持两种轨迹来源：
    - synthetic: 生成并保存模拟轨迹
    - deepladder: 直接读取 DeepLadder 的真实两列轨迹文件

    视频 profile 来源：
    - synthetic: 使用 SyntheticVideoProfileGenerator 生成模拟数据
    - real: 从 video_server 目录读取真实 DASH 视频提取特征和 chunk 大小
    """
    synthetic_trace_dir = data_root / "traces"
    video_dir = data_root / "video_profiles"

    if trace_source == "synthetic":
        if regenerate or not synthetic_trace_dir.exists() or not list(synthetic_trace_dir.glob("*.npz")):
            SyntheticTraceGenerator(seed=seed).generate_and_save_batch(output_dir=synthetic_trace_dir, num_traces=num_traces)
        traces = load_traces(synthetic_trace_dir)
    elif trace_source == "deepladder":
        resolved_trace_dir = Path(external_trace_dir or DEFAULT_DEEPLADDER_TRACE_DIR)
        traces = load_deepladder_traces(resolved_trace_dir, split=trace_split)
    else:
        raise ValueError(f"Unsupported trace source: {trace_source}")

    if video_source == "synthetic":
        if regenerate or not video_dir.exists() or not list(video_dir.glob("*.npz")):
            SyntheticVideoProfileGenerator(seed=seed).generate_and_save_batch(
                output_dir=video_dir,
                num_videos=num_videos,
                bitrate_candidates=DEFAULT_BITRATE_CANDIDATES,
            )
        videos = load_video_profiles(video_dir)
    elif video_source == "real":
        if video_server_dir is None:
            video_server_dir = ROOT / "video_server"
        resolved_video_dir = Path(video_server_dir)
        # Real video profiles are NOT cached — always regenerate from source
        generator = RealVideoProfileGenerator(video_server_dir=resolved_video_dir, seed=seed)
        # Save to the standard video profile directory for consistency
        videos = generator.generate_batch(num_videos=num_videos)
        save_video_profiles(videos, video_dir)
    else:
        raise ValueError(f"Unsupported video source: {video_source}")

    return traces, videos


def build_env(
    traces,
    videos,
    seed: int,
    num_clients: int,
    reward_config: dict | None = None,
    env_config: dict | None = None,
    # --- sequential / real_chunk mode ---
    mode: str = "one_shot",
    chunk_profile_path: str | None = None,
    train_video_ids: list | None = None,
    use_real_chunk_vmaf: bool = False,
) -> LadderSelectionEnv:
    """根据已加载数据构建服务器端 ladder 选择环境。

    论文设计固定使用 12 个候选码率，环境动作维度必须保持为 12。
    """
    trace_split_config = (env_config or {}).get("trace_split", {})
    env_config = env_config or {}
    return LadderSelectionEnv(
        traces=traces,
        video_profiles=videos,
        candidate_bitrates=DEFAULT_BITRATE_CANDIDATES,
        num_clients=num_clients,
        seed=seed,
        reward_config=reward_config,
        history_window_samples=trace_split_config.get("history_window_samples", 10),
        min_eval_samples=trace_split_config.get("min_eval_samples", 10),
        chunk_duration=env_config.get("chunk_duration", 4.0),
        buffer_size=env_config.get("buffer_size", 60.0),
        rtt_ms=env_config.get("rtt_ms", 80.0),
        ladder_size=5,
        mode=mode,
        chunk_profile_path=chunk_profile_path,
        train_video_ids=train_video_ids,
        use_real_chunk_vmaf=use_real_chunk_vmaf,
    )


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="Synthetic ladder optimization runner")
    parser.add_argument("--mode", choices=["generate-data", "train", "evaluate", "demo"], required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-traces", type=int, default=64)
    parser.add_argument("--num-videos", type=int, default=24)
    parser.add_argument("--num-clients", type=int, default=16)
    parser.add_argument("--updates", type=int, default=30)
    parser.add_argument("--episodes-per-update", type=int, default=12)
    parser.add_argument("--model-path", type=str, default=str(ROOT / "results" / "synthetic_ppo.pt"))
    parser.add_argument("--plot-dir", type=str, default=str(ROOT / "results" / "plots"))
    parser.add_argument("--data-root", type=str, default=str(ROOT / "data" / "synthetic"))
    parser.add_argument("--trace-source", choices=["synthetic", "deepladder"], default="synthetic")
    parser.add_argument("--trace-dir", type=str, default=str(DEFAULT_DEEPLADDER_TRACE_DIR))
    parser.add_argument("--trace-split", choices=["auto", "train", "test"], default="auto")
    parser.add_argument("--video-source", choices=["synthetic", "real"], default="synthetic")
    parser.add_argument("--video-server-dir", type=str, default=None)
    parser.add_argument("--regenerate-data", action="store_true")
    # 阶段2A: 配置化
    parser.add_argument("--config", type=str, default=None)  # 若不指定则用代码内 defaults
    return parser.parse_args()


def _load_config(config_path: str | None) -> dict:
    """加载 YAML 配置文件；若未指定路径则返回空 dict（使用代码内 defaults）。"""
    if config_path is None:
        return {}
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    """主执行流程，根据 mode 决定执行数据生成、训练、评估或演示。"""
    args = parse_args()

    # 阶段2A: 加载 YAML 配置（若指定了 --config）
    config = _load_config(args.config)

    # 固定随机种子，提升实验复现性。
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    data_root = Path(args.data_root)
    resolved_trace_split = resolve_trace_split(args.mode, args.trace_split)
    traces, videos = prepare_data(
        seed=args.seed,
        num_traces=args.num_traces,
        num_videos=args.num_videos,
        data_root=data_root,
        trace_source=args.trace_source,
        video_source=args.video_source,
        external_trace_dir=Path(args.trace_dir),
        trace_split=resolved_trace_split,
        regenerate=args.regenerate_data,
        video_server_dir=Path(args.video_server_dir) if args.video_server_dir else None,
    )

    if args.mode == "generate-data":
        # 只生成并保存数据，不进行训练或评估。
        print(
            json.dumps(
                {
                    "mode": "generate-data",
                    "data_root": str(data_root),
                    "trace_source": args.trace_source,
                    "video_source": args.video_source,
                    "trace_dir": str(Path(args.trace_dir)),
                    "trace_split": resolved_trace_split,
                    "trace_files": len(traces),
                    "video_profile_files": len(videos),
                },
                indent=2,
            )
        )
        return

    env = build_env(
        traces=traces,
        videos=videos,
        seed=args.seed,
        num_clients=args.num_clients,
        reward_config=config.get("reward", {}),
        env_config=config.get("env", {}),
        mode=config.get("mode", "one_shot"),
        chunk_profile_path=config.get("chunk_profile_path"),
        train_video_ids=config.get("train_video_ids"),
        use_real_chunk_vmaf=config.get("use_real_chunk_vmaf", False),
    )
    hidden_dims = config.get("model", {}).get("hidden_dims", [256, 128])
    model = ActorCriticNetwork(state_dim=env.observation_dim, action_dim=env.action_dim, hidden_dims=hidden_dims)

    # Log key dims for debugging
    print(f"[debug] env.observation_dim={env.observation_dim}, env.action_dim={env.action_dim}, env.ladder_size={env.ladder_size}", file=sys.stderr)
    training_cfg = config.get("training", {})
    trainer = PPOTrainer(
        env=env,
        model=model,
        learning_rate=training_cfg.get("learning_rate", 3e-4),
        gamma=training_cfg.get("gamma", 0.99),
        gae_lambda=training_cfg.get("gae_lambda", 0.95),
        clip_ratio=training_cfg.get("clip_ratio", 0.2),
        value_coef=training_cfg.get("value_coef", 0.5),
        entropy_coef=training_cfg.get("entropy_coef", 0.01),
        update_epochs=training_cfg.get("update_epochs", 4),
        minibatch_size=training_cfg.get("minibatch_size", 32),
        max_grad_norm=training_cfg.get("max_grad_norm", 0.5),
    )
    model_path = Path(args.model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    if args.mode == "train":
        # 训练 PPO 模型，并保存评估表现最好的参数。
        history = trainer.train(
            num_updates=args.updates,
            episodes_per_update=args.episodes_per_update,
            save_path=str(model_path),
        )
        plot_prefix = f"{args.trace_source}_{resolved_trace_split or 'all'}"
        plot_paths = trainer.save_training_artifacts(
            history=history,
            output_dir=Path(args.plot_dir),
            prefix=plot_prefix,
        )
        # train_ladders 已在 verbose 日志和 plot 中展示，打印 JSON 时剔除避免过长输出
        print(
            json.dumps(
                {
                    "mode": "train",
                    "data_root": str(data_root),
                    "trace_source": args.trace_source,
                    "trace_split": resolved_trace_split,
                    "history": {k: v for k, v in history.items() if k != "train_ladders"},
                    "saved_model": str(model_path),
                    "plot_dir": str(Path(args.plot_dir)),
                    "plot_files": plot_paths,
                },
                indent=2,
            )
        )
        return

    if model_path.exists():
        # 评估或演示前优先加载已有模型。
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
                    },
                    indent=2,
                )
            )

    if args.mode == "evaluate":
        # 统计策略在多个 episode 上的平均 reward 和 QoE。
        summary = trainer.evaluate(num_episodes=max(8, args.episodes_per_update))
        print(
            json.dumps(
                {
                    "mode": "evaluate",
                    "data_root": str(data_root),
                    "trace_source": args.trace_source,
                    "trace_split": resolved_trace_split,
                    "summary": summary,
                },
                indent=2,
            )
        )
        return

    # demo 模式下完整跑一个 episode，展示最终生成的 ladder。
    state = env.reset()
    ladder = []
    total_reward = 0.0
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
        if "ladder" in info:
            ladder = info["ladder"]
        total_reward += reward
        if done:
            print(
                json.dumps(
                    {
                        "mode": "demo",
                        "data_root": str(data_root),
                        "trace_source": args.trace_source,
                        "trace_split": resolved_trace_split,
                        "ladder": ladder,
                        "reward": total_reward,
                    },
                    indent=2,
                )
            )
            return


if __name__ == "__main__":
    main()
