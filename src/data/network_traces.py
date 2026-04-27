"""
Synthetic network trace utilities for the ladder-selection pipeline.

The first implementation stage uses only synthetic traces so the full
training/evaluation loop can run without external datasets.
"""

from __future__ import annotations

# 
# 这个文件负责生成、保存、加载和分析模拟网络轨迹数据。
# 强化学习环境会把这些轨迹当作客户端网络条件，用于评估不同 ladder 的效果。

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


DEFAULT_PROFILES = (
    "low_stable",
    "medium_variable",
    "high_stable",
    "bursty",
    "periodic",
)


@dataclass(frozen=True)
class Trace:
    """A synthetic bandwidth trace."""

    trace_id: str
    profile: str
    time_ms: np.ndarray
    throughput_mbps: np.ndarray

    @property
    def duration_sec(self) -> float:
        """根据时间轴计算整条轨迹的持续时长。"""
        if len(self.time_ms) < 2:
            return 0.0
        return float((self.time_ms[-1] - self.time_ms[0]) / 1000.0)

    def statistics(self) -> Dict[str, float]:
        """返回这条轨迹的均值、方差、分位数等统计信息。"""
        throughput = self.throughput_mbps
        return {
            "mean": float(np.mean(throughput)),
            "std": float(np.std(throughput)),
            "min": float(np.min(throughput)),
            "max": float(np.max(throughput)),
            "p25": float(np.percentile(throughput, 25)),
            "p75": float(np.percentile(throughput, 75)),
        }

    def save(self, filepath: str | Path) -> None:
        """把当前轨迹保存为压缩的 `.npz` 文件。"""
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            trace_id=self.trace_id,
            profile=self.profile,
            time_ms=self.time_ms.astype(np.float32),
            throughput_mbps=self.throughput_mbps.astype(np.float32),
        )

    @classmethod
    def load(cls, filepath: str | Path) -> "Trace":
        """从 `.npz` 文件中恢复一条轨迹对象。"""
        with np.load(Path(filepath), allow_pickle=False) as payload:
            return cls(
                trace_id=str(payload["trace_id"].item()),
                profile=str(payload["profile"].item()),
                time_ms=payload["time_ms"].astype(np.float32),
                throughput_mbps=payload["throughput_mbps"].astype(np.float32),
            )


class SyntheticTraceGenerator:
    """Generate a mix of synthetic network conditions."""

    PROFILE_RANGES = {
        "low_stable": (0.8, 1.8),
        "medium_variable": (2.0, 5.0),
        "high_stable": (6.0, 10.0),
        "bursty": (2.5, 6.5),
        "periodic": (2.0, 7.0),
    }

    def __init__(self, seed: int = 42):
        """初始化随机数生成器。"""
        self.rng = np.random.default_rng(seed)

    def generate_trace(
        self,
        profile: str = "medium_variable",
        duration_sec: int = 240,
        step_ms: int = 1000,
        base_bandwidth_mbps: Optional[float] = None,
        trace_id: Optional[str] = None,
    ) -> Trace:
        """生成一条指定网络类型的模拟轨迹。"""
        if profile not in self.PROFILE_RANGES:
            raise ValueError(f"Unsupported profile: {profile}")

        if step_ms <= 0:
            raise ValueError("step_ms must be positive")

        n_samples = max(8, int(duration_sec * 1000 / step_ms))
        time_ms = np.arange(n_samples, dtype=np.float32) * float(step_ms)

        low, high = self.PROFILE_RANGES[profile]
        base = float(base_bandwidth_mbps or self.rng.uniform(low, high))

        # 不同 profile 使用不同的波动模式来模拟网络环境。
        if profile == "low_stable":
            throughput = base + self.rng.normal(0.0, 0.08 * base, size=n_samples)
        elif profile == "medium_variable":
            drift = np.linspace(-0.2 * base, 0.2 * base, n_samples)
            noise = self.rng.normal(0.0, 0.22 * base, size=n_samples)
            throughput = base + drift + noise
        elif profile == "high_stable":
            throughput = base + self.rng.normal(0.0, 0.06 * base, size=n_samples)
        elif profile == "bursty":
            throughput = base + self.rng.normal(0.0, 0.12 * base, size=n_samples)
            burst_count = max(2, duration_sec // 45)
            for _ in range(burst_count):
                start = int(self.rng.integers(0, max(1, n_samples - 6)))
                width = int(self.rng.integers(2, min(10, n_samples - start + 1)))
                severity = float(self.rng.uniform(0.15, 0.45))
                throughput[start : start + width] *= severity
        else:
            phase = self.rng.uniform(0.0, 2.0 * np.pi)
            amplitude = 0.35 * base
            periodic = amplitude * np.sin(np.linspace(0.0, 4.0 * np.pi, n_samples) + phase)
            noise = self.rng.normal(0.0, 0.1 * base, size=n_samples)
            throughput = base + periodic + noise

        throughput = np.clip(throughput, 0.15, None).astype(np.float32)
        trace_id = trace_id or f"{profile}_{duration_sec}s_{self.rng.integers(1_000_000)}"
        return Trace(trace_id=trace_id, profile=profile, time_ms=time_ms, throughput_mbps=throughput)

    def generate_batch(
        self,
        num_traces: int = 64,
        profiles: Optional[Sequence[str]] = None,
        duration_range: Tuple[int, int] = (180, 300),
        step_ms: int = 1000,
    ) -> List[Trace]:
        """批量生成多条模拟轨迹。"""
        profiles = tuple(profiles or DEFAULT_PROFILES)
        traces: List[Trace] = []
        for idx in range(num_traces):
            profile = str(self.rng.choice(profiles))
            duration = int(self.rng.integers(duration_range[0], duration_range[1] + 1))
            traces.append(
                self.generate_trace(
                    profile=profile,
                    duration_sec=duration,
                    step_ms=step_ms,
                    trace_id=f"trace_{idx:04d}_{profile}",
                )
            )
        return traces

    def generate_and_save_batch(
        self,
        output_dir: str | Path,
        num_traces: int = 64,
        profiles: Optional[Sequence[str]] = None,
        duration_range: Tuple[int, int] = (180, 300),
        step_ms: int = 1000,
    ) -> List[Trace]:
        """批量生成轨迹并立即保存到磁盘。"""
        traces = self.generate_batch(
            num_traces=num_traces,
            profiles=profiles,
            duration_range=duration_range,
            step_ms=step_ms,
        )
        save_traces(traces, output_dir)
        return traces


class TraceAnalyzer:
    """Small helper utilities for trace statistics."""

    @staticmethod
    def compute_statistics(throughput: np.ndarray) -> Dict[str, float]:
        """对吞吐序列做基础统计。"""
        return {
            "mean": float(np.mean(throughput)),
            "std": float(np.std(throughput)),
            "min": float(np.min(throughput)),
            "max": float(np.max(throughput)),
            "median": float(np.median(throughput)),
            "cv": float(np.std(throughput) / max(np.mean(throughput), 1e-6)),
        }

    @staticmethod
    def detect_bursts(
        throughput: np.ndarray,
        threshold_factor: float = 0.5,
        min_duration: int = 2,
    ) -> List[Dict[str, float]]:
        """检测轨迹中明显的低带宽突发区间。"""
        median = float(np.median(throughput))
        threshold = median * threshold_factor
        bursts: List[Dict[str, float]] = []
        start: Optional[int] = None
        for idx, value in enumerate(throughput):
            if value < threshold and start is None:
                start = idx
            if value >= threshold and start is not None:
                duration = idx - start
                if duration >= min_duration:
                    bursts.append(
                        {
                            "start": float(start),
                            "end": float(idx),
                            "duration": float(duration),
                            "severity": float(np.min(throughput[start:idx]) / max(median, 1e-6)),
                        }
                    )
                start = None
        return bursts


class TracePool:
    """In-memory pool over synthetic traces."""

    def __init__(self, traces: Optional[Sequence[Trace]] = None):
        """初始化轨迹池。"""
        self.traces: List[Trace] = list(traces or [])

    @classmethod
    def from_generator(
        cls,
        generator: SyntheticTraceGenerator,
        num_traces: int = 64,
        profiles: Optional[Sequence[str]] = None,
        duration_range: Tuple[int, int] = (180, 300),
        step_ms: int = 1000,
    ) -> "TracePool":
        """直接通过生成器创建轨迹池。"""
        return cls(
            generator.generate_batch(
                num_traces=num_traces,
                profiles=profiles,
                duration_range=duration_range,
                step_ms=step_ms,
            )
        )

    @classmethod
    def from_directory(cls, trace_dir: str | Path) -> "TracePool":
        """从磁盘目录加载全部轨迹并构建轨迹池。"""
        return cls(load_traces(trace_dir))

    def add(self, trace: Trace) -> None:
        """向轨迹池中追加一条轨迹。"""
        self.traces.append(trace)

    def sample(self, count: int, rng: Optional[np.random.Generator] = None) -> List[Trace]:
        """随机采样若干条轨迹。"""
        if not self.traces:
            raise ValueError("TracePool is empty")
        rng = rng or np.random.default_rng()
        indices = rng.integers(0, len(self.traces), size=count)
        return [self.traces[int(index)] for index in indices]

    def get_random_trace(self, rng: Optional[np.random.Generator] = None) -> Trace:
        """随机获取一条轨迹。"""
        return self.sample(1, rng=rng)[0]


def load_trace(filepath: str) -> Tuple[np.ndarray, np.ndarray]:
    """Compatibility helper kept for older imports."""
    """兼容旧格式的双列文本轨迹加载函数。"""

    data = np.loadtxt(filepath)
    if data.ndim != 2 or data.shape[1] < 2:
        raise ValueError(f"Expected a two-column trace file: {filepath}")
    return data[:, 0].astype(np.float32), data[:, 1].astype(np.float32)


def load_two_column_trace_file(
    filepath: str | Path,
    *,
    time_unit: str = "sec",
    bandwidth_multiplier: float = 1.0,
    profile: str = "real",
) -> Trace:
    """Load a two-column trace file as a Trace object.

    The expected format is one row per sample:
    `time throughput`

    `time_unit` controls whether the first column is interpreted as seconds
    or milliseconds. The second column is interpreted as throughput in Mbps.
    """

    path = Path(filepath)
    data = np.loadtxt(path)
    if data.ndim != 2 or data.shape[1] < 2:
        raise ValueError(f"Expected a two-column trace file: {path}")

    time_values = data[:, 0].astype(np.float32)
    if time_unit == "sec":
        time_ms = time_values * 1000.0
    elif time_unit == "ms":
        time_ms = time_values
    else:
        raise ValueError(f"Unsupported time unit: {time_unit}")

    throughput_mbps = data[:, 1].astype(np.float32) * float(bandwidth_multiplier)
    throughput_mbps = np.clip(throughput_mbps, 0.01, None)
    return Trace(
        trace_id=path.stem,
        profile=profile,
        time_ms=time_ms.astype(np.float32),
        throughput_mbps=throughput_mbps.astype(np.float32),
    )


def load_deepladder_traces(
    input_dir: str | Path,
    *,
    split: str | None = None,
    bandwidth_multiplier: float = 0.95,
    profile: str = "deepladder",
) -> List[Trace]:
    """Load DeepLadder two-column network traces.

    DeepLadder uses `[time, bandwidth]` text files. The reference loader in
    their code multiplies the bandwidth by `0.95` to approximate TCP payload
    utilization, so this loader keeps that behavior by default.
    """

    directory = Path(input_dir)
    if split is not None:
        split_directory = directory / split
        if split_directory.exists() and split_directory.is_dir():
            directory = split_directory

    if not directory.exists():
        raise FileNotFoundError(f"DeepLadder trace directory does not exist: {directory}")

    trace_files = sorted(path for path in directory.iterdir() if path.is_file())
    if not trace_files:
        raise FileNotFoundError(f"No DeepLadder trace files found in: {directory}")

    traces = [
        load_two_column_trace_file(
            filepath=path,
            time_unit="sec",
            bandwidth_multiplier=bandwidth_multiplier,
            profile=profile,
        )
        for path in trace_files
    ]
    return traces


def save_traces(traces: Sequence[Trace], output_dir: str | Path) -> List[Path]:
    """把一组轨迹保存到指定目录。"""
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    for path in directory.glob("*.npz"):
        path.unlink()
    saved_paths: List[Path] = []
    for trace in traces:
        path = directory / f"{trace.trace_id}.npz"
        trace.save(path)
        saved_paths.append(path)
    return saved_paths


def load_traces(input_dir: str | Path) -> List[Trace]:
    """从指定目录加载全部 `.npz` 轨迹文件。"""
    directory = Path(input_dir)
    if not directory.exists():
        raise FileNotFoundError(f"Trace directory does not exist: {directory}")
    traces = [Trace.load(path) for path in sorted(directory.glob("*.npz"))]
    if not traces:
        raise FileNotFoundError(f"No saved trace files found in: {directory}")
    return traces


__all__ = [
    "DEFAULT_PROFILES",
    "SyntheticTraceGenerator",
    "Trace",
    "TraceAnalyzer",
    "TracePool",
    "load_deepladder_traces",
    "load_trace",
    "load_two_column_trace_file",
    "load_traces",
    "save_traces",
]

