"""
Server-side ladder selection environment for the synthetic-data MVP.
"""

from __future__ import annotations

#
# 这个文件定义服务器端码率阶梯选择环境。
# 当前版本中，智能体在一个 episode 内一次性输出整套 ladder 动作，
# 环境随后对该 ladder 做多客户端播放仿真并返回最终 reward。

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..data.network_traces import Trace
from ..features.bandwidth_binning import LogarithmicBandwidthBinner
from ..features.video_extractor import VideoProfile
from ..features.bitrate_history import BitrateHistoryTracker
from ..features.network_predictor import NetworkPredictor
from ..simulator.chunk_simulator import AggregateMetrics, ChunkLevelSimulator, MPCABR


@dataclass
class LadderEvaluation:
    """保存一次 ladder 评估的完整结果。"""
    ladder: List[int]
    metrics: AggregateMetrics
    reward: float


class LadderSelectionEnv:
    """An episodic environment that chooses a full ladder in a single step."""

    def __init__(
        self,
        traces: Sequence[Trace],
        video_profiles: Sequence[VideoProfile],
        candidate_bitrates: Optional[Sequence[int]] = None,
        ladder_size: int = 5,
        min_spacing_kbps: int = 200,
        min_coverage_kbps: int = 1200,
        num_clients: int = 16,
        simulator: Optional[ChunkLevelSimulator] = None,
        seed: int = 42,
        reward_config: Optional[dict] = None,
    ):
        """初始化强化学习环境。

        reward_config: dict，可选，结构为 {alpha: float, beta: float, lambda_f: float}
                       若为 None，则使用内部默认值 {alpha: 4.3, beta: 1.0, lambda_f: 0.1}
        """
        self.traces = list(traces)
        self.video_profiles = list(video_profiles)
        if not self.traces:
            raise ValueError("LadderSelectionEnv requires at least one trace")
        if not self.video_profiles:
            raise ValueError("LadderSelectionEnv requires at least one video profile")

        self.candidate_bitrates = np.asarray(sorted(candidate_bitrates or self.video_profiles[0].chunk_sizes.keys()), dtype=np.int32)
        self.ladder_size = ladder_size
        self.min_spacing_kbps = min_spacing_kbps
        self.min_coverage_kbps = min_coverage_kbps
        self.num_clients = num_clients
        self.simulator = simulator or ChunkLevelSimulator()
        self.rng = np.random.default_rng(seed)
        self.binner = LogarithmicBandwidthBinner()

        # Use only the available bitrates for the initial ladder
        self.previous_ladder = self._build_available_ladder()
        self.current_video: Optional[VideoProfile] = None
        self.current_traces: List[Trace] = []
        self.latest_evaluation: Optional[LadderEvaluation] = None

        # 子阶段2新增：H(12) 历史码率分布跟踪器
        self.history_tracker = BitrateHistoryTracker(window_size=100)
        # 子阶段2新增：F(8) 未来网络统计量预测器
        self.network_predictor = NetworkPredictor()

        # reward 配置（阶段2A）
        _rc = reward_config if reward_config is not None else {}
        self.alpha = _rc.get("alpha", 4.3)
        self.beta = _rc.get("beta", 1.0)
        self.lambda_f = _rc.get("lambda_f", 0.1)

        self.observation_dim = self._build_observation().shape[0]
        self.action_dim = len(self.candidate_bitrates)

    def reset(self) -> Dict[str, np.ndarray]:
        """重置环境，并随机抽取当前视频和客户端轨迹。"""
        self.current_video = self.video_profiles[int(self.rng.integers(0, len(self.video_profiles)))]
        indices = self.rng.integers(0, len(self.traces), size=self.num_clients)
        self.current_traces = [self.traces[int(index)] for index in indices]
        self.latest_evaluation = None
        # 重置历史跟踪器（新 episode 从零开始）
        self.history_tracker.reset()
        return self._state()

    def step(self, action: Sequence[int] | np.ndarray | float | np.floating) -> Tuple[Dict[str, np.ndarray], float, bool, Dict]:
        """
        执行一步动作。

        新论文方案：action 是 12 维 Z 向量（未归一化得分），环境内部执行 Top-5 得到最终 ladder。
        同时保持对旧格式（5 个 ladder indices）的兼容。
        """
        action_arr = np.asarray(action)
        is_Z_format = action_arr.shape == () or (action_arr.ndim == 1 and action_arr.shape[0] == self.action_dim)

        if is_Z_format:
            # 新格式：12 维 Z 向量，内部执行 Top-5
            Z = action_arr.astype(np.float32)
            topk_indices = np.argsort(Z)[-self.ladder_size:][::-1]
            topk_indices = np.sort(topk_indices)   # 升序排列
            ladder = self._indices_to_ladder(topk_indices.tolist())
        else:
            # 旧格式（兼容）：直接是 ladder indices
            action_indices = action_arr.astype(np.int64).reshape(-1)
            if action_indices.size != self.ladder_size:
                return self._state(), -10.0, True, {"invalid_action": True, "reason": "invalid_ladder_size"}
            if np.any(action_indices < 0) or np.any(action_indices >= self.action_dim):
                return self._state(), -10.0, True, {"invalid_action": True, "reason": "action_index_out_of_range"}
            ladder = self._indices_to_ladder(action_indices.tolist())
            topk_indices = action_indices  # 用于 H 更新

        evaluation = self.evaluate_ladder(ladder)
        self.previous_ladder = ladder
        self.latest_evaluation = evaluation

        # 更新 H(12)：将本次 Top-5 选中的 indices 记录到历史分布
        for idx in topk_indices:
            self.history_tracker.update(int(idx))
        info = {
            "ladder": ladder,
            "aggregate_metrics": evaluation.metrics,
            "reward": evaluation.reward,
        }
        return self._state(), evaluation.reward, True, info

    def evaluate_ladder(self, ladder: Sequence[int]) -> LadderEvaluation:
        """
        对一整套 ladder 做多客户端播放仿真并计算奖励。

        论文方案 reward:
            R = mean(QoE_i) - lambda_f * std(QoE_i)
            QoE_i = VMAF_mean - alpha * rebuffer_i - beta * smoothness_i
        alpha, beta, lambda_f 均从 self.alpha / self.beta / self.lambda_f 读取（阶段2A配置化）。
        VMAF_mean 等已在 ChunkLevelSimulator 的 SessionMetrics.qoe 中预计算。
        """
        if self.current_video is None or not self.current_traces:
            raise RuntimeError("Environment must be reset before ladder evaluation")

        ladder = sorted(int(value) for value in ladder)
        metrics = self.simulator.simulate_multi_client(
            bitrate_ladder=ladder,
            video_profile=self.current_video,
            network_traces=self.current_traces,
            abr_algorithm=MPCABR(),
        )
        # 论文方案 reward：mean(QoE) - λ * std(QoE)
        reward = float(metrics.mean_qoe - self.lambda_f * metrics.std_qoe)
        return LadderEvaluation(
            ladder=list(ladder),
            metrics=metrics,
            reward=reward,
        )

    def get_action_mask(self) -> np.ndarray:
        """返回候选码率的基础掩码。

        由于当前策略一次性输出整套 ladder，逐步约束是在策略内部完成的。
        环境侧的基础掩码因此退化为“全部候选码率均可参与打分”。
        """
        return np.ones(self.action_dim, dtype=np.float32)

    def sample_random_ladder(self) -> List[int]:
        """在当前约束下随机采样一套合法 ladder。"""
        while True:
            selected_indices: List[int] = []
            for _ in range(self.ladder_size):
                try:
                    mask = self._get_prefix_action_mask(selected_indices)
                except RuntimeError:
                    # 约束冲突时强制选择剩余最大索引（防御性 fallback）
                    remaining = np.setdiff1d(np.arange(self.action_dim), selected_indices)
                    action = int(remaining[-1])
                else:
                    valid_indices = np.flatnonzero(mask > 0)
                    if valid_indices.size == 0:
                        remaining = np.setdiff1d(np.arange(self.action_dim), selected_indices)
                        action = int(remaining[-1])
                    else:
                        action = int(self.rng.choice(valid_indices))
                selected_indices.append(action)
            ladder = self._indices_to_ladder(selected_indices)
            is_valid, _ = self._validate_ladder(ladder)
            if is_valid:
                return ladder

    def build_equal_spaced_ladder(self) -> List[int]:
        """构造一个等间隔固定 ladder，常用于基线对比。"""
        indices = np.linspace(0, len(self.candidate_bitrates) - 1, self.ladder_size, dtype=int)
        return sorted(int(self.candidate_bitrates[index]) for index in indices)

    def _build_available_ladder(self) -> List[int]:
        """从实际存在的码率中构造一个等间隔 ladder，用于初始化 previous_ladder。

        适用于 real 视频源（只有 2 个码率）而非完整的 12 码率候选集。
        """
        if len(self.candidate_bitrates) <= self.ladder_size:
            return sorted(int(b) for b in self.candidate_bitrates)
        indices = np.linspace(0, len(self.candidate_bitrates) - 1, self.ladder_size, dtype=int)
        return sorted(int(self.candidate_bitrates[index]) for index in indices)

    def build_pensieve_style_ladder(self) -> List[int]:
        """构造一个近似 Pensieve 默认风格的固定 ladder。"""
        reference = [300, 750, 1200, 1850, 2850]
        return [self._nearest_candidate(value) for value in reference]

    def _nearest_candidate(self, bitrate: int) -> int:
        """把目标码率映射到候选集合里最接近的码率。"""
        index = int(np.argmin(np.abs(self.candidate_bitrates - bitrate)))
        return int(self.candidate_bitrates[index])

    def _state(self) -> Dict[str, np.ndarray]:
        """返回当前环境状态，包括观测向量和动作掩码。"""
        return {
            "observation": self._build_observation(),
            "action_mask": self.get_action_mask(),
        }

    def _build_observation(self) -> np.ndarray:
        """
        论文方案 32 维状态向量:
            B(8): 带宽分布（对数分箱概率）
            H(12): 历史码率使用分布
            F(8): 未来网络统计量 [mean, std, min, max, p25, p50, p75, trend]
            V(4): 视频内容特征（SI/TI 初版）
        """
        if self.current_traces:
            trace_samples = np.concatenate([trace.throughput_mbps for trace in self.current_traces], axis=0)
        else:
            trace_samples = np.asarray([2.0, 4.0, 6.0], dtype=np.float32)

        # B(8): 带宽分布
        bandwidth_dist = self.binner.get_state_vector(trace_samples, include_edges=False)

        # H(12): 历史码率使用分布
        history_dist = self.history_tracker.get_distribution()

        # F(8): 未来网络统计量
        # 取第一条 trace 的完整数据作为"未来预测"代理（单步环境下近似）
        if self.current_traces:
            future_stats = self.network_predictor.compute_multi_client_stats(self.current_traces)
        else:
            future_stats = np.zeros(8, dtype=np.float32)

        # V(4): 视频内容特征（SI/TI 初版）
        video_feature = (
            self.current_video.feature.astype(np.float32)
            if self.current_video is not None
            else np.zeros(4, dtype=np.float32)
        )

        return np.concatenate([bandwidth_dist, history_dist, future_stats, video_feature]).astype(np.float32)

    def _normalize_ladder(self, ladder: Sequence[int]) -> np.ndarray:
        """把 ladder 归一化到 0 到 1 之间，方便网络输入。"""
        max_bitrate = float(self.candidate_bitrates[-1])
        padded = np.zeros(self.ladder_size, dtype=np.float32)
        for index, bitrate in enumerate(list(ladder)[: self.ladder_size]):
            padded[index] = float(bitrate) / max_bitrate
        return padded

    def _compute_storage_cost(self, ladder: Sequence[int], video: VideoProfile) -> float:
        """计算当前 ladder 相对高码率参考集合的存储成本。"""
        selected_cost = float(sum(np.mean(video.chunk_sizes[int(bitrate)]) for bitrate in ladder))
        max_cost = float(
            sum(np.mean(video.chunk_sizes[int(bitrate)]) for bitrate in self.candidate_bitrates[-self.ladder_size :])
        )
        return selected_cost / max(max_cost, 1e-6)

    def _compute_coverage_bonus(self, ladder: Sequence[int]) -> float:
        """根据 ladder 覆盖范围给出额外奖励。"""
        coverage = ladder[-1] - ladder[0]
        return float(min(coverage / float(self.min_coverage_kbps), 1.5) - 1.0)

    def _indices_to_ladder(self, action_indices: Sequence[int]) -> List[int]:
        """把候选码率索引序列映射成升序 ladder。"""
        return sorted(int(self.candidate_bitrates[int(index)]) for index in action_indices)

    def _validate_ladder(self, ladder: Sequence[int]) -> Tuple[bool, str]:
        """检查一套 ladder 是否满足去重、间隔和覆盖范围约束。"""
        ladder = list(int(value) for value in ladder)
        if len(ladder) != self.ladder_size:
            return False, "invalid_ladder_size"
        if len(set(ladder)) != len(ladder):
            return False, "duplicate_bitrates"
        for idx in range(len(ladder) - 1):
            if ladder[idx + 1] <= ladder[idx]:
                return False, "not_strictly_increasing"
            if ladder[idx + 1] - ladder[idx] < self.min_spacing_kbps:
                return False, "spacing_too_small"
        if ladder[-1] - ladder[0] < self.min_coverage_kbps:
            return False, "coverage_too_small"
        return True, "ok"

    def _get_prefix_action_mask(self, selected_indices: Sequence[int]) -> np.ndarray:
        """为随机基线构造逐步采样掩码。"""
        selected = [int(self.candidate_bitrates[int(index)]) for index in selected_indices]
        remaining_after_pick = self.ladder_size - len(selected) - 1
        mask = np.ones(self.action_dim, dtype=np.float32)
        lower_bound = -float("inf") if not selected else selected[-1] + self.min_spacing_kbps
        max_candidate = int(self.candidate_bitrates[-1]) - remaining_after_pick * self.min_spacing_kbps

        for idx, bitrate in enumerate(self.candidate_bitrates):
            bitrate = int(bitrate)
            if idx in selected_indices:
                mask[idx] = 0.0
            elif bitrate < lower_bound:
                mask[idx] = 0.0
            elif remaining_after_pick > 0 and bitrate > max_candidate:
                mask[idx] = 0.0

        if np.sum(mask) <= 0:
            raise RuntimeError("No valid actions remain; relax spacing or enlarge candidate set")
        return mask


__all__ = [
    "LadderEvaluation",
    "LadderSelectionEnv",
]

