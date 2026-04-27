"""环境子包。


- 这个包用于定义强化学习环境。
- 当前核心环境是服务器端码率阶梯选择环境。
"""

from .streaming_env import LadderEvaluation, LadderSelectionEnv

__all__ = ["LadderEvaluation", "LadderSelectionEnv"]
