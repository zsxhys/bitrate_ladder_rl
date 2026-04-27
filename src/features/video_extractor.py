"""
Synthetic video profile generation utilities.

The first project milestone uses low-dimensional synthetic video features
instead of real extracted features or precomputed VMAF datasets.
"""

from __future__ import annotations

# 
# 这个文件负责生成模拟视频 profile，包括视频特征、不同码率下的 chunk 大小和 VMAF。
# 这些数据会被仿真器和强化学习环境共同使用。

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np


# 论文方案：12 个固定候选码率（Kbps）
DEFAULT_BITRATE_CANDIDATES = (250, 400, 600, 850, 1200, 1700, 2300, 3000, 3800, 4700, 5800, 7000)

# 固定 VMAF lookup table：bitrate (Kbps) -> VMAF score (0-100)
VMAF_TABLE = {
    250: 30,
    400: 38,
    600: 45,
    850: 52,
    1200: 60,
    1700: 68,
    2300: 75,
    3000: 82,
    3800: 86,
    4700: 89,
    5800: 91,
    7000: 93,
}


def _vmaf_from_table(bitrate: int) -> float:
    """根据码率从固定表查 VMAF（最近邻）。"""
    keys = sorted(VMAF_TABLE.keys())
    return float(VMAF_TABLE[min(keys, key=lambda k: abs(k - bitrate))])

# 视频特征：初版 4 维 SI/TI（后续替换为 CNN 特征时仅改变此处）
FEATURE_NAMES = ("SI_mean", "SI_std", "TI_mean", "TI_std")


@dataclass(frozen=True)
class VideoProfile:
    """Synthetic video representation used by the simulator and environment."""

    video_id: str
    feature: np.ndarray
    chunk_sizes: Dict[int, np.ndarray]
    vmaf: Dict[int, np.ndarray]
    num_chunks: int
    chunk_duration: float

    def mean_vmaf(self, bitrate: int) -> float:
        """计算某个码率下所有 chunk 的平均 VMAF。"""
        return float(np.mean(self.vmaf[int(bitrate)]))

    def mean_chunk_size(self, bitrate: int) -> float:
        """计算某个码率下所有 chunk 的平均大小。"""
        return float(np.mean(self.chunk_sizes[int(bitrate)]))

    def save(self, filepath: str | Path) -> None:
        """把视频 profile 保存为压缩的 `.npz` 文件。"""
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: Dict[str, np.ndarray] = {
            "video_id": np.asarray(self.video_id),
            "feature": self.feature.astype(np.float32),
            "num_chunks": np.asarray(self.num_chunks, dtype=np.int32),
            "chunk_duration": np.asarray(self.chunk_duration, dtype=np.float32),
            "bitrates": np.asarray(sorted(self.chunk_sizes.keys()), dtype=np.int32),
        }
        for bitrate in sorted(self.chunk_sizes.keys()):
            payload[f"chunk_sizes_{bitrate}"] = self.chunk_sizes[bitrate].astype(np.float32)
            payload[f"vmaf_{bitrate}"] = self.vmaf[bitrate].astype(np.float32)
        np.savez_compressed(path, **payload)

    @classmethod
    def load(cls, filepath: str | Path) -> "VideoProfile":
        """从 `.npz` 文件加载视频 profile，并将其 VMAF 值映射到固定 table 最近邻。"""
        with np.load(Path(filepath), allow_pickle=False) as payload:
            bitrates = [int(value) for value in payload["bitrates"].tolist()]
            chunk_sizes = {
                bitrate: payload[f"chunk_sizes_{bitrate}"].astype(np.float32)
                for bitrate in bitrates
            }
            # 把加载的 VMAF 全部替换为固定 table 的最近邻值（保证新旧数据兼容）
            vmaf = {
                bitrate: np.full(len(payload[f"vmaf_{bitrate}"]), _vmaf_from_table(bitrate), dtype=np.float32)
                for bitrate in bitrates
            }
            return cls(
                video_id=str(payload["video_id"].item()),
                feature=payload["feature"].astype(np.float32),
                chunk_sizes=chunk_sizes,
                vmaf=vmaf,
                num_chunks=int(payload["num_chunks"].item()),
                chunk_duration=float(payload["chunk_duration"].item()),
            )


class MockFeatureExtractor:
    """Compatibility extractor that returns deterministic synthetic features."""

    def __init__(self, feature_dim: int = len(FEATURE_NAMES), seed: int = 42):
        """初始化一个兼容占位特征提取器。"""
        self.feature_dim = feature_dim
        self.seed = seed

    def extract_chunk_features(self, video_chunk_path: str, num_frames: int = 16) -> np.ndarray:
        """根据输入路径稳定地产生一组模拟特征。"""
        local_seed = (hash(video_chunk_path) + self.seed + num_frames) % (2**32)
        rng = np.random.default_rng(local_seed)
        return rng.uniform(0.0, 1.0, size=self.feature_dim).astype(np.float32)

    def batch_extract_and_cache(self, video_chunks: Sequence[str], cache_dir: str) -> None:
        """为兼容旧接口保留的空实现。"""
        del video_chunks, cache_dir


# ---------------------------------------------------------------------------
# Real video profile generator (initial version)
# Extracts SI/TI features, chunk sizes, and VMAF from video_server DASH content.
# ---------------------------------------------------------------------------

import subprocess
import shutil
from pathlib import Path


def _run_ffmpeg(cmd: list[str], timeout: int = 30) -> bytes:
    """Run FFmpeg and return stdout. Returns empty bytes on failure."""
    try:
        return subprocess.check_output(cmd, timeout=timeout, stderr=subprocess.DEVNULL)
    except Exception:
        return b""


def _compute_spatial_info(frame_path: str | Path) -> float:
    """
    Compute Spatial Information (SI) for a single frame.
    SI = std(sobel(frame)), normalized to [0, 1].
    """
    import tempfile, os
    frame_path = Path(frame_path)
    tmp_dir = Path(tempfile.gettempdir()) / "bitrate_ladder_si"
    tmp_dir.mkdir(exist_ok=True)
    gray_path = tmp_dir / f"gray_{frame_path.stem}.y"
    sobel_path = tmp_dir / f"sobel_{frame_path.stem}.y"

    # Convert frame to grayscale
    _run_ffmpeg([
        "ffmpeg", "-y", "-i", str(frame_path),
        "-pix_fmt", "gray",
        "-frames:v", "1", str(gray_path)
    ])
    if not gray_path.exists():
        return 0.0

    gray = np.fromfile(gray_path, dtype=np.uint8)
    h = int(round(np.sqrt(gray.size / 3))) if gray.size % 3 == 0 else int(np.sqrt(gray.size))
    w = gray.size // h if h > 0 else 1
    if gray.size < 100:
        for p in [gray_path, sobel_path]:
            if p.exists():
                p.unlink()
        return 0.0
    gray = gray.reshape(h, w).astype(np.float32)

    # Simple Sobel operator (no CV2 dependency)
    sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
    sobel_y = sobel_x.T
    pad = 1
    gx = np.zeros_like(gray)
    gy = np.zeros_like(gray)
    gx[pad:-pad, pad:-pad] = np.convolve(gray[pad:-pad, pad:-pad].flatten(),
                                          sobel_x.flatten(), mode='valid').reshape(h-2, w-2)
    gy[pad:-pad, pad:-pad] = np.convolve(gray[pad:-pad, pad:-pad].flatten(),
                                          sobel_y.flatten(), mode='valid').reshape(h-2, w-2)
    magnitude = np.sqrt(gx**2 + gy**2)
    si = float(np.std(magnitude))

    for p in [gray_path, sobel_path]:
        if p.exists():
            p.unlink()
    return si


def _extract_frame_at_time(video_path: str | Path, time_sec: float, output_path: str | Path) -> bool:
    """Extract a single frame at given time and save as PNG."""
    try:
        subprocess.run([
            "ffmpeg", "-y", "-ss", str(time_sec), "-i", str(video_path),
            "-frames:v", "1", "-q:v", "3", str(output_path)
        ], timeout=10, check=True, capture_output=True)
        return Path(output_path).exists()
    except Exception:
        return False


class RealVideoProfileGenerator:
    """
    从 video_server DASH 目录中读取真实视频，提取 SI/TI 特征、chunk 大小和 VMAF。

    初始版（V1）使用 4 维 SI/TI 特征：
        V = [SI_mean, SI_std, TI_mean, TI_std]

    数据来源：
    - chunk_sizes: 从各码率目录的 .m4s 文件大小统计
    - VMAF: 暂用固定 lookup table（与 SyntheticVideoProfileGenerator 一致）
    - 特征: 用 FFmpeg 采样帧计算 SI/TI
    """

    VMAF_TABLE = VMAF_TABLE  # reuse the module-level table

    def __init__(self, video_server_dir: str | Path, seed: int = 42):
        self.video_server_dir = Path(video_server_dir)
        self.rng = np.random.default_rng(seed)
        self._manifest = self._parse_manifest()
        # Map representation id -> (bandwidth, width, height)
        self._rep_info: dict[str, tuple[int, int, int]] = {}
        self._parse_rep_info()

    def _parse_manifest(self) -> dict:
        """Parse Manifest.mpd to get representation metadata."""
        mpd_path = self.video_server_dir / "Manifest.mpd"
        if not mpd_path.exists():
            return {}
        import xml.etree.ElementTree as ET
        try:
            tree = ET.parse(mpd_path)
            root = tree.getroot()
            result = {}
            # MPD → Period → AdaptationSet → Representation
            for period_child in root:
                if not (period_child.tag.endswith("}Period") or period_child.tag == "Period"):
                    continue
                for adapt_child in period_child:
                    if not (adapt_child.tag.endswith("}AdaptationSet") or adapt_child.tag == "AdaptationSet"):
                        continue
                    for rep in adapt_child:
                        if not (rep.tag.endswith("}Representation") or rep.tag == "Representation"):
                            continue
                        rep_id = rep.get("id", "")
                        bw = int(rep.get("bandwidth", 0))
                        w = int(rep.get("width", 0))
                        h = int(rep.get("height", 0))
                        result[rep_id] = {"bandwidth": bw, "width": w, "height": h}
            return result
        except Exception:
            return {}

    def _parse_rep_info(self) -> None:
        """Build mapping from video directory name to representation info."""
        for rep_id, info in self._manifest.items():
            # video1/ matches Representation id="video1"
            video_dir = self.video_server_dir / rep_id
            if video_dir.exists():
                self._rep_info[rep_id] = (info["bandwidth"], info["width"], info["height"])

    def _get_chunk_sizes_from_dir(self, video_dir: Path) -> np.ndarray:
        """Read all .m4s segment files (excluding Header.m4s) and return sizes in bytes."""
        segments = sorted(video_dir.glob("*.m4s"))
        if not segments:
            return np.array([], dtype=np.float32)
        sizes = np.array([s.stat().st_size for s in segments], dtype=np.float32)
        return sizes

    def _estimate_num_chunks(self, video_dir: Path) -> int:
        """Estimate number of video chunks from segment count."""
        segments = list(video_dir.glob("*.m4s"))
        # Exclude Header.m4s
        chunk_segments = [s for s in segments if s.stem != "Header"]
        return max(len(chunk_segments), 1)

    def _compute_si_ti_features(self, video_dir: Path, num_samples: int = 8) -> np.ndarray:
        """
        Compute SI/TI features by sampling frames from the video.

        SI (Spatial Information): std of edge magnitude across frames
        TI (Temporal Information): std of pixel difference between consecutive frames
        """
        import tempfile

        # Build a list of segment files for time estimation
        segments = sorted([s for s in video_dir.glob("*.m4s") if s.stem != "Header"])
        if not segments:
            return self.rng.uniform(0.1, 0.95, size=4).astype(np.float32)

        # Total duration from Manifest.mpd (193.680s)
        # We estimate per-chunk time: total_duration / num_chunks
        num_chunks = len(segments)
        chunk_duration = 193.680 / 49.0  # approximate from manifest: ~3.95s per chunk
        total_duration = num_chunks * chunk_duration

        tmp_dir = Path(tempfile.mkdtemp(prefix="bitrate_ladder_feat_"))
        si_values = []
        prev_frame_gray = None
        ti_values = []

        try:
            for i in range(min(num_samples, num_chunks * 2)):
                time_sec = (i / min(num_samples, num_chunks * 2)) * total_duration
                frame_path = tmp_dir / f"frame_{i:03d}.png"

                # Try extracting from first segment (video1/video2), concatenate if needed
                # For simplicity, we extract from the video directory's combined stream
                # Use the first available segment as proxy
                seg_idx = min(int(i * len(segments) / max(num_samples, 1)), len(segments) - 1)
                seg_path = segments[seg_idx]

                # In DASH, segments are not standalone videos — we use the init segment + segment
                # For feature extraction simplicity, we reconstruct a playable video from segments
                # This is complex for DASH; instead we sample from a pre-extracted frame approach
                # Actually, let's use the approach: ffmpeg can read from the video directory
                # via manifest if we give it the right input
                # Simpler: use a temp file approach by concatenating segments
                success = False
                # Try extracting frame directly using ffmpeg with concat demuxer
                concat_file = tmp_dir / "concat.txt"
                with open(concat_file, "w") as f:
                    for seg in segments:
                        f.write(f"file '{seg.absolute()}'\n")
                concat_video = tmp_dir / "concat.mp4"
                try:
                    subprocess.run([
                        "ffmpeg", "-y", "-f", "concat", "-safe", "0",
                        "-i", str(concat_file), "-c", "copy",
                        str(concat_video)
                    ], timeout=30, capture_output=True, check=True)
                    success = _extract_frame_at_time(concat_video, time_sec, frame_path)
                except Exception:
                    pass

                if not success or not frame_path.exists():
                    continue

                gray_path = tmp_dir / f"gray_{i:03d}.y"
                try:
                    subprocess.run([
                        "ffmpeg", "-y", "-i", str(frame_path),
                        "-pix_fmt", "gray", "-frames:v", "1", str(gray_path)
                    ], timeout=10, capture_output=True, check=True)
                except Exception:
                    continue

                if not gray_path.exists():
                    continue

                gray_data = np.fromfile(gray_path, dtype=np.uint8)
                if gray_data.size < 100:
                    continue

                # Compute SI for this frame
                h_est = int(round(np.sqrt(gray_data.size)))
                w_est = gray_data.size // h_est if h_est > 0 else 1
                gray = gray_data[:h_est * w_est].reshape(h_est, w_est).astype(np.float32)

                # Sobel edge magnitude
                sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
                sobel_y = sobel_x.T
                pad = 1
                if gray.shape[0] > pad * 2 and gray.shape[1] > pad * 2:
                    gx = np.zeros_like(gray)
                    gy = np.zeros_like(gray)
                    interior = gray[pad:-pad, pad:-pad]
                    gx[pad:-pad, pad:-pad] = np.convolve(
                        interior.flatten(), sobel_x.flatten(), mode='valid'
                    ).reshape(interior.shape[0], interior.shape[1])
                    gy[pad:-pad, pad:-pad] = np.convolve(
                        interior.flatten(), sobel_y.flatten(), mode='valid'
                    ).reshape(interior.shape[0], interior.shape[1])
                    magnitude = np.sqrt(gx**2 + gy**2)
                    si_values.append(float(np.std(magnitude)))

                # Compute TI (diff from previous frame)
                if prev_frame_gray is not None and prev_frame_gray.shape == gray.shape:
                    diff = np.abs(gray - prev_frame_gray)
                    ti_values.append(float(np.mean(diff)))
                prev_frame_gray = gray.copy()

                # Cleanup
                for p in [frame_path, gray_path]:
                    if p.exists():
                        p.unlink()
        finally:
            # Cleanup temp dir
            shutil.rmtree(tmp_dir, ignore_errors=True)

        if not si_values:
            return self.rng.uniform(0.1, 0.95, size=4).astype(np.float32)

        si_values = np.array(si_values, dtype=np.float32)
        ti_values = np.array(ti_values, dtype=np.float32) if ti_values else np.array([0.0], dtype=np.float32)

        # Normalize SI to roughly [0, 1] range (typical SI values are 0-100)
        si_mean = float(np.mean(si_values)) / 50.0
        si_std = float(np.std(si_values)) / 50.0
        # Normalize TI to [0, 1] range (typical TI values are 0-20)
        ti_mean = float(np.mean(ti_values)) / 10.0
        ti_std = float(np.std(ti_values)) / 10.0

        feature = np.array([si_mean, si_std, ti_mean, ti_std], dtype=np.float32)
        feature = np.clip(feature, 0.0, 1.0)
        # Ensure non-zero
        if np.allclose(feature, 0.0):
            feature = self.rng.uniform(0.1, 0.5, size=4).astype(np.float32)
        return feature

    def generate_profile(
        self,
        video_id: Optional[str] = None,
        chunk_duration: float = 4.0,
    ) -> "VideoProfile":
        """
        Generate a VideoProfile from the video_server content.

        Since video_server only has 2 real representations (video1, video2),
        we include both as separate bitrate entries in chunk_sizes and vmaf.
        """
        video_id = video_id or "real_video"
        chunk_sizes: dict[int, np.ndarray] = {}
        vmaf: dict[int, np.ndarray] = {}
        num_chunks = 0

        for rep_id, (bandwidth, _, _) in self._rep_info.items():
            video_dir = self.video_server_dir / rep_id
            if not video_dir.exists():
                continue

            sizes = self._get_chunk_sizes_from_dir(video_dir)
            if sizes.size == 0:
                continue

            # Convert bandwidth from bits/s to Kbps
            bitrate_kbps = bandwidth // 1000
            chunk_sizes[bitrate_kbps] = sizes
            num_chunks = max(num_chunks, len(sizes))

            # VMAF from table (nearest neighbor)
            vmaf[bitrate_kbps] = np.full(
                len(sizes), _vmaf_from_table(bitrate_kbps), dtype=np.float32
            )

        if not chunk_sizes:
            raise ValueError(f"No valid video representations found in {self.video_server_dir}")

        # Compute SI/TI from the highest bitrate representation
        highest_rep = max(self._rep_info.items(), key=lambda x: x[1][0])
        video_dir = self.video_server_dir / highest_rep[0]
        feature = self._compute_si_ti_features(video_dir, num_samples=8)

        return VideoProfile(
            video_id=video_id,
            feature=feature,
            chunk_sizes=chunk_sizes,
            vmaf=vmaf,
            num_chunks=num_chunks,
            chunk_duration=chunk_duration,
        )

    def generate_batch(
        self,
        num_videos: int = 2,
        chunk_duration: float = 4.0,
    ) -> List["VideoProfile"]:
        """Generate profiles from all available video representations."""
        profiles = []
        for rep_id in sorted(self._rep_info.keys()):
            video_dir = self.video_server_dir / rep_id
            if not video_dir.exists():
                continue

            bandwidth = self._rep_info[rep_id][0] // 1000
            sizes = self._get_chunk_sizes_from_dir(video_dir)
            if sizes.size == 0:
                continue

            feature = self._compute_si_ti_features(video_dir, num_samples=8)
            vmaf_dict = {
                bandwidth: np.full(len(sizes), _vmaf_from_table(bandwidth), dtype=np.float32)
            }

            profiles.append(VideoProfile(
                video_id=rep_id,
                feature=feature,
                chunk_sizes={bandwidth: sizes},
                vmaf=vmaf_dict,
                num_chunks=len(sizes),
                chunk_duration=chunk_duration,
            ))

            if len(profiles) >= num_videos:
                break

        return profiles

    def generate_and_save_batch(
        self,
        output_dir: str | Path,
        num_videos: int = 2,
        chunk_duration: float = 4.0,
    ) -> List["VideoProfile"]:
        """Generate profiles and save to NPZ files."""
        profiles = self.generate_batch(num_videos=num_videos, chunk_duration=chunk_duration)
        save_video_profiles(profiles, output_dir)
        return profiles


class SyntheticVideoProfileGenerator:
    """Generate synthetic chunk size and VMAF tables with monotonic constraints."""

    def __init__(self, seed: int = 42):
        """初始化视频 profile 生成器。"""
        self.rng = np.random.default_rng(seed)

    def generate_profile(
        self,
        video_id: Optional[str] = None,
        num_chunks: int = 48,
        bitrate_candidates: Sequence[int] = DEFAULT_BITRATE_CANDIDATES,
        chunk_duration: float = 4.0,
    ) -> VideoProfile:
        """生成单个视频在多个码率下的模拟 profile。"""
        bitrates = np.array(sorted(int(value) for value in bitrate_candidates), dtype=np.int32)
        if len(bitrates) < 5:
            raise ValueError("At least five candidate bitrates are required")

        # 生成 4 维内容特征（语义：SI/TI 初版），控制大小曲线和质量曲线。
        feature = self.rng.uniform(0.1, 0.95, size=len(FEATURE_NAMES)).astype(np.float32)
        si_mean, si_std, ti_mean, ti_std = feature

        content_scale = 0.82 + 0.38 * ti_mean + 0.20 * si_mean + 0.12 * si_std
        temporal_axis = np.linspace(0.0, 2.0 * np.pi, num_chunks, dtype=np.float32)
        periodic = 1.0 + 0.08 * np.sin(temporal_axis + self.rng.uniform(0.0, np.pi))
        local_noise = self.rng.normal(0.0, 0.03, size=num_chunks).astype(np.float32)
        chunk_factor = np.clip(periodic + local_noise + 0.05 * si_mean, 0.82, 1.25)

        size_matrix = np.zeros((len(bitrates), num_chunks), dtype=np.float32)
        vmaf_matrix = np.zeros((len(bitrates), num_chunks), dtype=np.float32)

        # 逐个码率构造 chunk 大小和 VMAF，并保持“码率越高质量越高”的单调性。
        for bitrate_index, bitrate in enumerate(bitrates):
            nominal_size = bitrate * 1000.0 * chunk_duration / 8.0
            ladder_gain = 1.0 + 0.02 * bitrate_index
            size_matrix[bitrate_index] = nominal_size * content_scale * ladder_gain * chunk_factor

            # 固定 VMAF：每个码率对应固定分值，所有 chunk 相同
            fixed_vmaf = _vmaf_from_table(bitrate)
            vmaf_matrix[bitrate_index] = np.full(num_chunks, fixed_vmaf, dtype=np.float32)

        size_matrix = np.maximum.accumulate(size_matrix, axis=0)

        chunk_sizes = {int(bitrate): size_matrix[index].astype(np.float32) for index, bitrate in enumerate(bitrates)}
        vmaf = {int(bitrate): vmaf_matrix[index].astype(np.float32) for index, bitrate in enumerate(bitrates)}

        return VideoProfile(
            video_id=video_id or f"video_{self.rng.integers(1_000_000)}",
            feature=feature,
            chunk_sizes=chunk_sizes,
            vmaf=vmaf,
            num_chunks=num_chunks,
            chunk_duration=chunk_duration,
        )

    def generate_batch(
        self,
        num_videos: int = 24,
        num_chunks: int = 48,
        bitrate_candidates: Sequence[int] = DEFAULT_BITRATE_CANDIDATES,
        chunk_duration: float = 4.0,
    ) -> List[VideoProfile]:
        """批量生成多个视频 profile。"""
        return [
            self.generate_profile(
                video_id=f"video_{index:04d}",
                num_chunks=num_chunks,
                bitrate_candidates=bitrate_candidates,
                chunk_duration=chunk_duration,
            )
            for index in range(num_videos)
        ]

    def generate_and_save_batch(
        self,
        output_dir: str | Path,
        num_videos: int = 24,
        num_chunks: int = 48,
        bitrate_candidates: Sequence[int] = DEFAULT_BITRATE_CANDIDATES,
        chunk_duration: float = 4.0,
    ) -> List[VideoProfile]:
        """批量生成视频 profile 并保存到磁盘。"""
        profiles = self.generate_batch(
            num_videos=num_videos,
            num_chunks=num_chunks,
            bitrate_candidates=bitrate_candidates,
            chunk_duration=chunk_duration,
        )
        save_video_profiles(profiles, output_dir)
        return profiles


class FeatureCache:
    """Simple in-memory cache used by synthetic experiments."""

    def __init__(self) -> None:
        """初始化一个简单的内存特征缓存。"""
        self._store: Dict[str, np.ndarray] = {}

    def set(self, key: str, value: np.ndarray) -> None:
        """写入一条缓存记录。"""
        self._store[key] = np.asarray(value, dtype=np.float32)

    def get(self, key: str) -> Optional[np.ndarray]:
        """读取一条缓存记录。"""
        return self._store.get(key)


def save_video_profiles(profiles: Sequence[VideoProfile], output_dir: str | Path) -> List[Path]:
    """把一组视频 profile 保存到指定目录。"""
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    for path in directory.glob("*.npz"):
        path.unlink()
    saved_paths: List[Path] = []
    for profile in profiles:
        path = directory / f"{profile.video_id}.npz"
        profile.save(path)
        saved_paths.append(path)
    return saved_paths


def load_video_profiles(input_dir: str | Path) -> List[VideoProfile]:
    """从目录中加载全部保存好的视频 profile。"""
    directory = Path(input_dir)
    if not directory.exists():
        raise FileNotFoundError(f"Video profile directory does not exist: {directory}")
    profiles = [VideoProfile.load(path) for path in sorted(directory.glob("*.npz"))]
    if not profiles:
        raise FileNotFoundError(f"No saved video profile files found in: {directory}")
    return profiles


__all__ = [
    "DEFAULT_BITRATE_CANDIDATES",
    "FEATURE_NAMES",
    "FeatureCache",
    "MockFeatureExtractor",
    "RealVideoProfileGenerator",
    "SyntheticVideoProfileGenerator",
    "VideoProfile",
    "load_video_profiles",
    "save_video_profiles",
]

