"""
Chunk-level streaming simulator used for synthetic-data experiments.
"""

from __future__ import annotations

# 
# 这个文件负责播放仿真，是环境计算 reward 的核心。
# 给定 ladder、视频 profile 和网络轨迹后，它会模拟 chunk 下载、缓冲区变化和 QoE。

from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np

from ..data.network_traces import Trace
from ..features.video_extractor import VideoProfile


@dataclass
class SessionMetrics:
    """保存单个客户端会话的播放指标。"""
    qoe: float
    rebuffer_time: float
    avg_bitrate: float
    avg_quality: float
    smoothness: float
    bitrate_history: List[int]
    buffer_history: List[float]
    throughput_history: List[float]
    quality_history: List[float]


@dataclass
class AggregateMetrics:
    """保存多客户端聚合后的统计指标。"""
    mean_qoe: float
    std_qoe: float
    mean_rebuffer: float
    mean_bitrate: float
    mean_quality: float
    mean_smoothness: float
    client_metrics: List[SessionMetrics]


class MPCABR:
    """A lightweight MPC-style ABR controller over a provided ladder."""

    def __init__(self, safety_factor: float = 0.9, lookback: int = 5):
        """初始化一个轻量级 MPC 风格 ABR 控制器。"""
        self.safety_factor = safety_factor
        self.lookback = lookback

    def select_bitrate(
        self,
        available_bitrates: Sequence[int],
        buffer_size: float,
        throughput_history: Sequence[float],
        next_chunk_sizes: Dict[int, float],
        last_bitrate: int,
    ) -> int:
        """根据带宽历史、缓冲区和候选 ladder 选择下一个 chunk 的码率。"""
        if throughput_history:
            recent = np.asarray(throughput_history[-self.lookback :], dtype=np.float32)
            pred_throughput = float(len(recent) / np.sum(1.0 / np.clip(recent, 1e-6, None)))
        else:
            pred_throughput = max(1.0, min(available_bitrates) / 1000.0)

        best_bitrate = int(min(available_bitrates))
        best_score = -float("inf")
        max_bitrate = float(max(available_bitrates))

        # 遍历所有候选码率，选择综合分数最高的那个。
        for bitrate in sorted(int(value) for value in available_bitrates):
            chunk_size_bytes = float(next_chunk_sizes[bitrate])
            est_download_time = chunk_size_bytes * 8.0 / (pred_throughput * 1_000_000.0)
            est_rebuffer = max(est_download_time - buffer_size, 0.0)
            smoothness = abs(bitrate - last_bitrate) / max_bitrate
            quality_gain = np.log1p(bitrate / 300.0)
            score = quality_gain - 4.3 * est_rebuffer - 0.8 * smoothness
            feasible = bitrate / 1000.0 <= pred_throughput * self.safety_factor
            if feasible:
                score += 0.2
            if score > best_score:
                best_score = score
                best_bitrate = bitrate
        return best_bitrate


class ChunkLevelSimulator:
    """Chunk-level playback simulator driven purely by synthetic inputs."""

    def __init__(
        self,
        chunk_duration: float = 4.0,
        buffer_size: float = 60.0,
        rtt_ms: float = 80.0,
        qoe_alpha: float = 4.3,
        qoe_beta: float = 1.0,
    ):
        """初始化 chunk 级播放仿真器。"""
        self.chunk_duration = chunk_duration
        self.buffer_size_limit = buffer_size
        self.rtt_ms = rtt_ms
        self.qoe_alpha = qoe_alpha
        self.qoe_beta = qoe_beta

    def simulate_session(
        self,
        bitrate_ladder: Sequence[int],
        video_profile: VideoProfile,
        network_trace: Trace,
        abr_algorithm: str | MPCABR = "mpc",
        vmaf_override: Optional[Dict[str, float]] = None,
    ) -> SessionMetrics:
        """模拟单个客户端完整观看一个视频的播放过程。"""
        ladder = sorted(int(value) for value in bitrate_ladder)
        abr = abr_algorithm if isinstance(abr_algorithm, MPCABR) else MPCABR()

        buffer_level = 0.0
        trace_ptr = 0
        step_sec = self._trace_step_seconds(network_trace)
        total_rebuffer = 0.0
        bitrate_history: List[int] = []
        buffer_history: List[float] = []
        throughput_history: List[float] = []
        quality_history: List[float] = []

        # 按 chunk 逐步模拟下载、缓冲区变化和重缓冲事件。
        for chunk_index in range(video_profile.num_chunks):
            available_sizes = {bitrate: float(video_profile.chunk_sizes[bitrate][chunk_index]) for bitrate in ladder}
            last_bitrate = bitrate_history[-1] if bitrate_history else ladder[0]
            selected_bitrate = abr.select_bitrate(
                available_bitrates=ladder,
                buffer_size=buffer_level,
                throughput_history=throughput_history,
                next_chunk_sizes=available_sizes,
                last_bitrate=last_bitrate,
            )

            throughput = float(network_trace.throughput_mbps[min(trace_ptr, len(network_trace.throughput_mbps) - 1)])
            chunk_size_bytes = float(video_profile.chunk_sizes[selected_bitrate][chunk_index])
            download_time = chunk_size_bytes * 8.0 / (throughput * 1_000_000.0) + self.rtt_ms / 1000.0
            rebuffer_time = max(download_time - buffer_level, 0.0)
            total_rebuffer += rebuffer_time

            buffer_level = max(buffer_level - download_time, 0.0)
            buffer_level = min(buffer_level + self.chunk_duration, self.buffer_size_limit)

            bitrate_history.append(selected_bitrate)
            buffer_history.append(buffer_level)
            throughput_history.append(throughput)
            quality_history.append(
                float(vmaf_override[str(selected_bitrate)])
                if vmaf_override is not None
                else float(video_profile.vmaf[selected_bitrate][chunk_index])
            )

            trace_ptr = min(
                trace_ptr + max(1, int(np.ceil(download_time / max(step_sec, 1e-6)))),
                len(network_trace.throughput_mbps) - 1,
            )

        return self._compute_final_metrics(
            bitrate_history=bitrate_history,
            buffer_history=buffer_history,
            throughput_history=throughput_history,
            quality_history=quality_history,
            total_rebuffer=total_rebuffer,
        )

    def simulate_multi_client(
        self,
        bitrate_ladder: Sequence[int],
        video_profile: VideoProfile,
        network_traces: Sequence[Trace],
        abr_algorithm: str | MPCABR = "mpc",
        vmaf_override: Optional[Dict[str, float]] = None,
    ) -> AggregateMetrics:
        """对多个客户端轨迹批量仿真，并聚合成整体指标。"""
        client_metrics = [
            self.simulate_session(
                bitrate_ladder=bitrate_ladder,
                video_profile=video_profile,
                network_trace=trace,
                abr_algorithm=abr_algorithm,
                vmaf_override=vmaf_override,
            )
            for trace in network_traces
        ]
        qoes = np.asarray([item.qoe for item in client_metrics], dtype=np.float32)
        return AggregateMetrics(
            mean_qoe=float(np.mean(qoes)),
            std_qoe=float(np.std(qoes)),
            mean_rebuffer=float(np.mean([item.rebuffer_time for item in client_metrics])),
            mean_bitrate=float(np.mean([item.avg_bitrate for item in client_metrics])),
            mean_quality=float(np.mean([item.avg_quality for item in client_metrics])),
            mean_smoothness=float(np.mean([item.smoothness for item in client_metrics])),
            client_metrics=client_metrics,
        )

    @staticmethod
    def _trace_step_seconds(trace: Trace) -> float:
        """根据轨迹时间轴计算采样间隔。"""
        if len(trace.time_ms) < 2:
            return 1.0
        return float((trace.time_ms[1] - trace.time_ms[0]) / 1000.0)

    def _compute_final_metrics(
        self,
        bitrate_history: Sequence[int],
        buffer_history: Sequence[float],
        throughput_history: Sequence[float],
        quality_history: Sequence[float],
        total_rebuffer: float,
    ) -> SessionMetrics:
        """把播放历史转换成 QoE、平均码率、平滑度等最终指标。"""
        bitrates = np.asarray(bitrate_history, dtype=np.float32)
        qualities = np.asarray(quality_history, dtype=np.float32)
        avg_bitrate = float(np.mean(bitrates))
        avg_quality = float(np.mean(qualities) / 100.0)
        smoothness = float(np.mean(np.abs(np.diff(qualities))) / 100.0) if len(qualities) > 1 else 0.0
        qoe = float(avg_quality - self.qoe_alpha * total_rebuffer - self.qoe_beta * smoothness)
        return SessionMetrics(
            qoe=qoe,
            rebuffer_time=float(total_rebuffer),
            avg_bitrate=avg_bitrate,
            avg_quality=avg_quality,
            smoothness=smoothness,
            bitrate_history=list(int(value) for value in bitrate_history),
            buffer_history=[float(value) for value in buffer_history],
            throughput_history=[float(value) for value in throughput_history],
            quality_history=[float(value) for value in quality_history],
        )


__all__ = [
    "AggregateMetrics",
    "ChunkLevelSimulator",
    "MPCABR",
    "SessionMetrics",
]
