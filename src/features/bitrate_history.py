"""
BitrateHistoryTracker: maintains a sliding-window frequency distribution
over the 12 candidate bitrates based on which ones were selected by clients.
"""

import numpy as np

from .video_extractor import DEFAULT_BITRATE_CANDIDATES


class BitrateHistoryTracker:
    """
    Tracks which bitrates are selected over a sliding window and returns
    a frequency distribution (12-dimensional probability vector).

    This corresponds to the H (12-dim) component of the paper's state:
    H = [u1, u2, ..., u12]  where ui = frequency of the i-th candidate
    bitrate being selected in the most recent N chunks.
    """

    def __init__(self, window_size: int = 100):
        """
        window_size: number of recent selections to keep in the sliding window.
        """
        self.window_size = window_size
        self._buffer: list[int] = []          # stores bitrate indices (0 to 11)
        self._distribution: np.ndarray = np.zeros(len(DEFAULT_BITRATE_CANDIDATES), dtype=np.float32)

    def update(self, bitrate_idx: int) -> None:
        """
        Record that the bitrate at index `bitrate_idx` was selected.
        bitrate_idx: integer in [0, 11]
        """
        if not (0 <= bitrate_idx < len(DEFAULT_BITRATE_CANDIDATES)):
            raise ValueError(f"bitrate_idx must be in [0, {len(DEFAULT_BITRATE_CANDIDATES) - 1}], got {bitrate_idx}")
        self._buffer.append(bitrate_idx)
        if len(self._buffer) > self.window_size:
            self._buffer.pop(0)
        self._recompute_distribution()

    def get_distribution(self) -> np.ndarray:
        """
        Returns the frequency distribution over the 12 candidate bitrates.
        Returns a numpy array of shape (12,), sum = 1.0 (returns zero vector if no data).
        """
        return self._distribution.copy()

    def reset(self) -> None:
        """Clear the sliding window (call at the start of each episode)."""
        self._buffer.clear()
        self._distribution = np.zeros(len(DEFAULT_BITRATE_CANDIDATES), dtype=np.float32)

    def _recompute_distribution(self) -> None:
        """Recompute the probability distribution from the current buffer."""
        if len(self._buffer) == 0:
            self._distribution = np.zeros(len(DEFAULT_BITRATE_CANDIDATES), dtype=np.float32)
            return
        counts = np.zeros(len(DEFAULT_BITRATE_CANDIDATES), dtype=np.float32)
        for idx in self._buffer:
            counts[idx] += 1.0
        self._distribution = counts / len(self._buffer)
