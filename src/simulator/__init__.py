"""仿真子包。


- 这个包提供播放仿真组件。
- 包括单客户端播放仿真、多客户端聚合指标和轻量级 MPC ABR 控制器。
"""

from .chunk_simulator import AggregateMetrics, ChunkLevelSimulator, MPCABR, SessionMetrics

__all__ = ["AggregateMetrics", "ChunkLevelSimulator", "MPCABR", "SessionMetrics"]
