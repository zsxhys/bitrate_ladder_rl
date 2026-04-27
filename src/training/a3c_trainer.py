"""
Legacy compatibility wrapper.

The synthetic MVP uses PPO rather than the older placeholder A3C trainer.
"""

from .ppo_trainer import PPOTrainer

# 
# 这个文件是兼容层，保留 A3CTrainer 这个旧名字，实际行为等同于 PPOTrainer。


class A3CTrainer(PPOTrainer):
    """Compatibility alias so older imports keep working."""
    """A3CTrainer 当前只是 PPOTrainer 的兼容别名。"""


__all__ = ["A3CTrainer", "PPOTrainer"]
