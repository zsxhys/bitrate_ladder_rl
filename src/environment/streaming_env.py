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
from ..features.video_extractor import DEFAULT_BITRATE_CANDIDATES, VideoProfile
from ..features.bitrate_history import BitrateHistoryTracker
from ..features.network_predictor import NetworkPredictor
from ..simulator.chunk_simulator import AggregateMetrics, ChunkLevelSimulator, MPCABR


# ---------------------------------------------------------------------------
# ChunkProfile types (used in sequential / real_chunk mode)
# ---------------------------------------------------------------------------
from ..features.chunk_profile_loader import ChunkProfileLoader, ChunkProfile


@dataclass
class LadderEvaluation:
    """保存一次 ladder 评估的完整结果。"""
    ladder: List[int]
    metrics: AggregateMetrics
    reward: float
    video_id: Optional[str] = None
    chunk_idx: Optional[int] = None
    start_time: Optional[float] = None
    end_time: Optional[float] = None


class LadderSelectionEnv:
    """An episodic environment that chooses a full ladder in a single step.

    Supports two modes:
    - "one_shot" (default): one ladder decision per episode, synthetic/single-video profile.
    - "sequential": one chunk at a time, real chunk profiles from chunk_profiles.jsonl.
    """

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
        history_window_samples: int = 10,
        min_eval_samples: int = 10,
        chunk_duration: float = 4.0,
        buffer_size: float = 60.0,
        rtt_ms: float = 80.0,
        # --- sequential / real_chunk mode ---
        mode: str = "one_shot",
        chunk_profile_path: Optional[str] = None,
        train_video_ids: Optional[List[str]] = None,
        use_real_chunk_vmaf: bool = False,
    ):
        """初始化强化学习环境。

        reward_config: dict，可选，结构为 {alpha: float, beta: float, lambda_f: float}
                       若为 None，则使用内部默认值 {alpha: 4.3, beta: 1.0, lambda_f: 0.1}
        """
        if mode not in ("one_shot", "sequential"):
            raise ValueError(f"mode must be 'one_shot' or 'sequential', got: {mode}")
        self.mode = mode

        self.traces = list(traces)
        self.video_profiles = list(video_profiles) if video_profiles is not None else []
        if not self.traces:
            raise ValueError("LadderSelectionEnv requires at least one trace")
        if not self.video_profiles and self.mode != "sequential":
            raise ValueError("LadderSelectionEnv requires at least one video profile")

        if candidate_bitrates is not None and list(candidate_bitrates) != list(DEFAULT_BITRATE_CANDIDATES):
            raise ValueError(
                "candidate_bitrates must match DEFAULT_BITRATE_CANDIDATES exactly: "
                f"{list(DEFAULT_BITRATE_CANDIDATES)}"
            )
        if self.mode != "sequential":
            self._validate_video_profiles_cover_fixed_candidates()
        self.candidate_bitrates = np.asarray(DEFAULT_BITRATE_CANDIDATES, dtype=np.int32)
        self.ladder_size = ladder_size
        self.min_spacing_kbps = min_spacing_kbps
        self.min_coverage_kbps = min_coverage_kbps
        self.num_clients = num_clients
        self.history_window_samples = int(history_window_samples)
        self.min_eval_samples = int(min_eval_samples)
        self.chunk_duration = float(chunk_duration)
        self.buffer_size = float(buffer_size)
        self.rtt_ms = float(rtt_ms)
        if self.history_window_samples <= 0:
            raise ValueError("history_window_samples must be positive")
        if self.min_eval_samples <= 0:
            raise ValueError("min_eval_samples must be positive")
        self.rng = np.random.default_rng(seed)
        self.binner = LogarithmicBandwidthBinner()

        # reward 配置（阶段2A）
        _rc = reward_config if reward_config is not None else {}
        self.alpha = _rc.get("alpha", 4.3)
        self.beta = _rc.get("beta", 1.0)
        self.lambda_f = _rc.get("lambda_f", 0.1)
        if simulator is None:
            self.simulator = ChunkLevelSimulator(
                chunk_duration=self.chunk_duration,
                buffer_size=self.buffer_size,
                rtt_ms=self.rtt_ms,
                qoe_alpha=self.alpha,
                qoe_beta=self.beta,
            )
        else:
            self.simulator = simulator
            if isinstance(self.simulator, ChunkLevelSimulator):
                self.simulator.chunk_duration = self.chunk_duration
                self.simulator.buffer_size_limit = self.buffer_size
                self.simulator.rtt_ms = self.rtt_ms
                self.simulator.qoe_alpha = self.alpha
                self.simulator.qoe_beta = self.beta

        # Use only the available bitrates for the initial ladder
        self.previous_ladder = self._build_available_ladder()
        self.current_video: Optional[VideoProfile] = None
        self.current_traces: List[Trace] = []
        self.history_traces: List[Trace] = []
        self.eval_traces: List[Trace] = []
        self.trace_split_indices: List[int] = []
        self.latest_evaluation: Optional[LadderEvaluation] = None

        # 子阶段2新增：H(12) 历史码率分布跟踪器
        self.history_tracker = BitrateHistoryTracker(window_size=100)
        # 子阶段2新增：F(8) 历史观测窗口网络统计量提取器
        self.network_predictor = NetworkPredictor()

        # --- sequential / real_chunk mode ---
        if mode not in ("one_shot", "sequential"):
            raise ValueError(f"mode must be 'one_shot' or 'sequential', got: {mode}")
        self.mode = mode
        self.use_real_chunk_vmaf = use_real_chunk_vmaf

        if self.mode == "sequential":
            if not chunk_profile_path:
                raise ValueError("sequential mode requires chunk_profile_path")
            if not train_video_ids:
                raise ValueError("sequential mode requires train_video_ids")
            self._chunk_loader = ChunkProfileLoader(chunk_profile_path)
            available = set(self._chunk_loader.get_video_ids())
            for vid in train_video_ids:
                if vid not in available:
                    raise ValueError(f"train_video_id='{vid}' not found in {chunk_profile_path}")
            self._train_video_ids = list(train_video_ids)
            self.current_chunks = []
            self.chunk_idx = 0
            self.chunk_duration = 2.0
            self.current_chunk = None
        else:
            self._chunk_loader = None
            self._train_video_ids = None
            self.current_chunks = []
            self.chunk_idx = 0
            self.current_chunk = None

        self.observation_dim = self._build_observation().shape[0]
        self.action_dim = len(self.candidate_bitrates)

    def _validate_video_profiles_cover_fixed_candidates(self) -> None:
        """确保每个视频 profile 覆盖固定的 12 个候选码率。"""
        required = set(int(bitrate) for bitrate in DEFAULT_BITRATE_CANDIDATES)
        for video_profile in self.video_profiles:
            chunk_bitrates = set(int(bitrate) for bitrate in video_profile.chunk_sizes.keys())
            vmaf_bitrates = set(int(bitrate) for bitrate in video_profile.vmaf.keys())
            missing_chunk_sizes = sorted(required - chunk_bitrates)
            missing_vmaf = sorted(required - vmaf_bitrates)
            if missing_chunk_sizes or missing_vmaf:
                video_id = getattr(video_profile, "video_id", "<unknown>")
                raise ValueError(
                    f"Video profile {video_id} does not cover fixed candidate bitrates. "
                    f"missing chunk_sizes={missing_chunk_sizes}; missing vmaf={missing_vmaf}"
                )

    def reset(self) -> Dict[str, np.ndarray]:
        """重置环境，并随机抽取当前视频和客户端轨迹。

        sequential 模式下：随机选择一个 train_video_id，加载其 chunk 列表，chunk_idx=0。
        """
        if self.mode == "sequential":
            chosen_video_id = str(self.rng.choice(self._train_video_ids))
            self.current_chunks = self._chunk_loader.get_chunks(chosen_video_id)
            self.chunk_idx = 0
            self.current_chunk = self.current_chunks[self.chunk_idx]
            # Dummy video profile for simulator (chunk_sizes structure only;
            # actual quality from vmaf_override in step())
            num_chunks = len(self.current_chunks)
            self.current_video = VideoProfile(
                video_id=chosen_video_id,
                feature=np.zeros(4, dtype=np.float32),
                chunk_sizes={k: np.ones(num_chunks, dtype=np.float32) * 100.0 for k in DEFAULT_BITRATE_CANDIDATES},
                vmaf={k: np.ones(num_chunks, dtype=np.float32) * 80.0 for k in DEFAULT_BITRATE_CANDIDATES},
                num_chunks=num_chunks,
                chunk_duration=self.chunk_duration,
            )
        else:
            self.current_video = self.video_profiles[int(self.rng.integers(0, len(self.video_profiles)))]
            self.current_chunks = []
            self.chunk_idx = 0
            self.current_chunk = None
        indices = self.rng.integers(0, len(self.traces), size=self.num_clients)
        self.current_traces = [self.traces[int(index)] for index in indices]
        self.history_traces, self.eval_traces, self.trace_split_indices = self._split_traces_for_episode(
            self.current_traces
        )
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

        vmaf_override: Optional[Dict[str, float]] = None
        if self.mode == "sequential" and self.use_real_chunk_vmaf and self.current_chunk is not None:
            vmaf_override = self.current_chunk.vmaf_by_bitrate

        evaluation = self.evaluate_ladder(ladder, vmaf_override=vmaf_override)
        self.previous_ladder = ladder
        self.latest_evaluation = evaluation

        # 更新 H(12)：将本次 Top-5 选中的 indices 记录到历史分布
        for idx in topk_indices:
            self.history_tracker.update(int(idx))

        # sequential mode: determine done and advance chunk_idx
        next_chunk_idx = None
        if self.mode == "sequential":
            is_last_chunk = (self.chunk_idx >= len(self.current_chunks) - 1)
            if is_last_chunk:
                done = True
                # Store chunk metadata for info before clearing
                video_id = self.current_chunk.video_id if self.current_chunk else None
                chunk_idx_used = self.chunk_idx
                start_time = self.current_chunk.start_time if self.current_chunk else None
                end_time = self.current_chunk.end_time if self.current_chunk else None
                self.current_chunk = None
            else:
                done = False
                video_id = self.current_chunk.video_id if self.current_chunk else None
                chunk_idx_used = self.chunk_idx
                next_chunk_idx = self.chunk_idx + 1
                start_time = self.current_chunk.start_time if self.current_chunk else None
                end_time = self.current_chunk.end_time if self.current_chunk else None
                # Advance to next chunk
                self.chunk_idx += 1
                self.current_chunk = self.current_chunks[self.chunk_idx]
        else:
            done = True
            video_id = None
            chunk_idx_used = None
            next_chunk_idx = None
            start_time = None
            end_time = None

        info = {
            "ladder": ladder,
            "aggregate_metrics": evaluation.metrics,
            "reward": evaluation.reward,
            # sequential metadata
            "video_id": video_id,
            "chunk_idx_used": chunk_idx_used,
            "next_chunk_idx": next_chunk_idx,
            "start_time": start_time,
            "end_time": end_time,
            "done": done,
        }

        return self._state(), evaluation.reward, done, info

    def evaluate_ladder(
        self,
        ladder: Sequence[int],
        vmaf_override: Optional[Dict[str, float]] = None,
        dummy_video_profile: Optional[VideoProfile] = None,
    ) -> LadderEvaluation:
        """
        对一整套 ladder 做多客户端播放仿真并计算奖励。

        论文方案 reward:
            R = mean(QoE_i) - lambda_f * std(QoE_i)
            QoE_i = VMAF_mean - alpha * rebuffer_i - beta * smoothness_i
        alpha, beta, lambda_f 均从 self.alpha / self.beta / self.lambda_f 读取（阶段2A配置化）。
        VMAF_mean 等已在 ChunkLevelSimulator 的 SessionMetrics.qoe 中预计算。

        sequential 模式使用 dummy_video_profile（仅提供 num_chunks 和 chunk_sizes 结构），
        实际 VMAF 来自 vmaf_override。
        """
        if not self.eval_traces:
            raise RuntimeError("Environment must be reset before ladder evaluation")
        if self.current_video is None and self.mode != "sequential":
            raise RuntimeError("Environment must be reset before ladder evaluation")

        ladder = sorted(int(value) for value in ladder)
        video_for_sim = self.current_video if self.current_video is not None else dummy_video_profile
        if video_for_sim is None:
            raise RuntimeError("No video profile available for simulation")
        metrics = self.simulator.simulate_multi_client(
            bitrate_ladder=ladder,
            video_profile=video_for_sim,
            network_traces=self.eval_traces,
            abr_algorithm=MPCABR(),
            vmaf_override=vmaf_override,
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
            F(8): 历史窗口网络统计量 [min, p10, p25, p50, p75, p90, max, std]
            V(4): 视频内容特征（SI/TI 初版）
        """
        if self.history_traces:
            trace_samples = np.concatenate([trace.throughput_mbps for trace in self.history_traces], axis=0)
        else:
            trace_samples = np.asarray([2.0, 4.0, 6.0], dtype=np.float32)

        # B(8): 带宽分布
        bandwidth_dist = self.binner.get_state_vector(trace_samples, include_edges=False)

        # H(12): 历史码率使用分布
        history_dist = self.history_tracker.get_distribution()

        # F(8): 仅从 ladder 生成前可观测的历史窗口提取网络统计量
        if self.history_traces:
            network_stats = self.network_predictor.compute_multi_client_stats(self.history_traces)
        else:
            network_stats = np.zeros(8, dtype=np.float32)

        # V(4): 视频内容特征（SI/TI 初版）
        # sequential 模式：使用当前 chunk 的 features_v4
        if self.mode == "sequential" and self.current_chunk is not None:
            video_feature = np.asarray(self.current_chunk.features_v4, dtype=np.float32)
        elif self.current_video is not None:
            video_feature = self.current_video.feature.astype(np.float32)
        else:
            video_feature = np.zeros(4, dtype=np.float32)

        return np.concatenate([bandwidth_dist, history_dist, network_stats, video_feature]).astype(np.float32)

    def _split_traces_for_episode(self, traces: Sequence[Trace]) -> Tuple[List[Trace], List[Trace], List[int]]:
        """把每条 trace 切成历史观测窗口和后续评估窗口。"""
        history_traces: List[Trace] = []
        eval_traces: List[Trace] = []
        split_indices: List[int] = []
        required_samples = self.history_window_samples + self.min_eval_samples

        for trace in traces:
            sample_count = int(len(trace.throughput_mbps))
            if sample_count < required_samples:
                raise ValueError(
                    f"Trace {trace.trace_id} has {sample_count} samples, but requires at least "
                    f"history_window_samples + min_eval_samples = "
                    f"{self.history_window_samples} + {self.min_eval_samples} = {required_samples}"
                )
            if len(trace.time_ms) != sample_count:
                raise ValueError(
                    f"Trace {trace.trace_id} has mismatched time_ms and throughput_mbps lengths: "
                    f"{len(trace.time_ms)} vs {sample_count}"
                )

            split_idx = self.history_window_samples
            history_traces.append(self._slice_trace(trace, 0, split_idx, "history"))
            eval_traces.append(self._slice_trace(trace, split_idx, None, "eval"))
            split_indices.append(split_idx)

        return history_traces, eval_traces, split_indices

    @staticmethod
    def _slice_trace(trace: Trace, start_idx: int, end_idx: Optional[int], suffix: str) -> Trace:
        """按样本索引切分 Trace，并保留仿真所需字段。"""
        return Trace(
            trace_id=f"{trace.trace_id}_{suffix}",
            profile=trace.profile,
            time_ms=trace.time_ms[start_idx:end_idx].astype(np.float32),
            throughput_mbps=trace.throughput_mbps[start_idx:end_idx].astype(np.float32),
        )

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
