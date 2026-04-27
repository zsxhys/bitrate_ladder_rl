"""特征与视频 profile 子包。


- 这个包用于放带宽特征处理和模拟视频 profile 生成逻辑。
- 环境状态里的网络分布特征和视频特征都来自这里。
"""

from .bandwidth_binning import AdaptiveBandwidthBinner, LogarithmicBandwidthBinner
from .video_extractor import (
    DEFAULT_BITRATE_CANDIDATES,
    FEATURE_NAMES,
    FeatureCache,
    MockFeatureExtractor,
    SyntheticVideoProfileGenerator,
    VideoProfile,
    load_video_profiles,
    save_video_profiles,
)

__all__ = [
    "AdaptiveBandwidthBinner",
    "DEFAULT_BITRATE_CANDIDATES",
    "FEATURE_NAMES",
    "FeatureCache",
    "LogarithmicBandwidthBinner",
    "MockFeatureExtractor",
    "SyntheticVideoProfileGenerator",
    "VideoProfile",
    "load_video_profiles",
    "save_video_profiles",
]
