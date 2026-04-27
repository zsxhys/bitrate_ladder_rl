"""项目主包入口。


- 这个文件用于统一导出项目中最常用的核心组件。
- 外部代码可以直接从 `src` 包导入环境、模型、训练器和数据生成器。
"""

__version__ = "0.2.0"

from .data.network_traces import SyntheticTraceGenerator, Trace, TracePool
from .environment.streaming_env import LadderSelectionEnv
from .features.bandwidth_binning import LogarithmicBandwidthBinner
from .features.video_extractor import SyntheticVideoProfileGenerator, VideoProfile
from .models.actor_critic import ActorCriticNetwork
from .training.ppo_trainer import PPOTrainer

__all__ = [
    "ActorCriticNetwork",
    "LadderSelectionEnv",
    "LogarithmicBandwidthBinner",
    "PPOTrainer",
    "SyntheticTraceGenerator",
    "SyntheticVideoProfileGenerator",
    "Trace",
    "TracePool",
    "VideoProfile",
]
