"""Small ablation runner for synthetic ladder-selection settings."""

from __future__ import annotations

# 
# 这个脚本用于做小规模消融实验，比较不同环境约束设置的影响。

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

from src.data.network_traces import SyntheticTraceGenerator, load_traces
from src.environment.streaming_env import LadderSelectionEnv
from src.features.video_extractor import (
    DEFAULT_BITRATE_CANDIDATES,
    SyntheticVideoProfileGenerator,
    load_video_profiles,
)
from src.models.actor_critic import ActorCriticNetwork
from src.training.ppo_trainer import PPOTrainer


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
    min_spacing_kbps: int = 200,
    min_coverage_kbps: int = 1200,
) -> LadderSelectionEnv:
    """按实验入口配置构造 LadderSelectionEnv。"""
    config = config if config is not None else _load_config()
    return LadderSelectionEnv(
        traces=traces,
        video_profiles=videos,
        candidate_bitrates=DEFAULT_BITRATE_CANDIDATES,
        num_clients=num_clients,
        min_spacing_kbps=min_spacing_kbps,
        min_coverage_kbps=min_coverage_kbps,
        seed=seed,
        reward_config=config.get("reward", {}),
    )


def run_variant(seed: int, min_spacing_kbps: int, min_coverage_kbps: int) -> dict:
    """运行一组消融配置，并返回结果摘要。"""
    config = _load_config()
    data_root = ROOT / "data" / "synthetic" / f"ablation_seed_{seed}"
    trace_dir = data_root / "traces"
    video_dir = data_root / "video_profiles"
    # 每组配置使用单独的数据目录，避免实验结果相互污染。
    if not list(trace_dir.glob("*.npz")):
        SyntheticTraceGenerator(seed=seed).generate_and_save_batch(output_dir=trace_dir, num_traces=48)
    if not list(video_dir.glob("*.npz")):
        SyntheticVideoProfileGenerator(seed=seed).generate_and_save_batch(
            output_dir=video_dir,
            num_videos=16,
            bitrate_candidates=DEFAULT_BITRATE_CANDIDATES,
        )
    traces = load_traces(trace_dir)
    videos = load_video_profiles(video_dir)
    env = build_experiment_env(
        traces=traces,
        videos=videos,
        num_clients=12,
        min_spacing_kbps=min_spacing_kbps,
        min_coverage_kbps=min_coverage_kbps,
        seed=seed,
        config=config,
    )
    model = ActorCriticNetwork(state_dim=env.observation_dim, action_dim=env.action_dim)
    trainer = PPOTrainer(env=env, model=model)
    history = trainer.train(num_updates=20, episodes_per_update=8)
    summary = trainer.evaluate(num_episodes=6)
    return {
        "min_spacing_kbps": min_spacing_kbps,
        "min_coverage_kbps": min_coverage_kbps,
        "data_root": str(data_root),
        "final_train_reward": history["train_reward"][-1],
        "final_eval_reward": summary["mean_reward"],
    }


def main() -> None:
    """执行预设的几组消融配置。"""
    variants = [
        run_variant(42, min_spacing_kbps=200, min_coverage_kbps=1200),
        run_variant(43, min_spacing_kbps=300, min_coverage_kbps=1200),
        run_variant(44, min_spacing_kbps=200, min_coverage_kbps=1600),
    ]
    print(json.dumps(variants, indent=2))


if __name__ == "__main__":
    main()
