"""训练子包。


- 这个包负责训练算法相关代码。
- 当前以 PPO 训练器为主，同时保留 A3CTrainer 的兼容别名。
"""

from .a3c_trainer import A3CTrainer
from .ppo_trainer import PPOTrainer

__all__ = ["A3CTrainer", "PPOTrainer"]
