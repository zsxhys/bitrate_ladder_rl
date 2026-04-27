"""模型子包。


- 这个包用于存放强化学习模型结构。
- 当前核心模型是 PPO 所使用的 Actor-Critic 网络。
"""

from .actor_critic import ActorCriticNetwork

__all__ = ["ActorCriticNetwork"]
