"""
NetworkPredictor: computes future-bandwidth statistics from a Trace.

This corresponds to the F (8-dim) component of the paper's state:
F = [mean, std, min, max, p25, p50, p75, trend]
"""

import numpy as np
from typing import Optional

# Avoid circular import
Trace = Optional


class NetworkPredictor:
    """
    Computes 8-dimensional future network statistics from a network trace.

    F = [mean, std, min, max, p25, p50, p75, trend]
      where trend is the slope of a linear regression over the future samples.
    """

    def compute_stats(self, trace, current_time_ms: float) -> np.ndarray:
        """
        Compute future-network statistics from the given time onward.

        Parameters
        ----------
        trace : Trace
            A Trace object with (time_ms, throughput_mbps) arrays.
        current_time_ms : float
            The timestamp from which "future" starts.

        Returns
        -------
        np.ndarray of shape (8,)
            [mean, std, min, max, p25, p50, p75, trend]
        """
        time_ms = trace.time_ms
        throughput = trace.throughput_mbps

        # Find the index where time >= current_time_ms
        future_mask = time_ms >= current_time_ms
        future_tp = throughput[future_mask]

        if future_tp.size == 0:
            # No future data: return zeros
            return np.zeros(8, dtype=np.float32)

        # Basic statistics
        mean = float(np.mean(future_tp))
        std = float(np.std(future_tp)) if future_tp.size > 1 else 0.0
        min_val = float(np.min(future_tp))
        max_val = float(np.max(future_tp))
        p25 = float(np.percentile(future_tp, 25))
        p50 = float(np.percentile(future_tp, 50))
        p75 = float(np.percentile(future_tp, 75))

        # Trend: linear regression slope over future samples
        trend = self._compute_trend(time_ms[future_mask], future_tp)

        return np.array(
            [mean, std, min_val, max_val, p25, p50, p75, trend],
            dtype=np.float32
        )

    def compute_historical_stats(self, trace) -> np.ndarray:
        """
        Compute statistics over the entire trace (no time window).
        Useful as a fallback when future data is not available.
        """
        return self.compute_stats(trace, current_time_ms=trace.time_ms[0])

    def compute_multi_client_stats(self, traces) -> np.ndarray:
        """
        Compute statistics from all client traces concatenated.

        F = [min, p10, p25, p50, p75, p90, max, std]
        """
        all_bw = np.concatenate([t.throughput_mbps for t in traces])
        return np.array(
            [
                float(np.min(all_bw)),
                float(np.percentile(all_bw, 10)),
                float(np.percentile(all_bw, 25)),
                float(np.percentile(all_bw, 50)),
                float(np.percentile(all_bw, 75)),
                float(np.percentile(all_bw, 90)),
                float(np.max(all_bw)),
                float(np.std(all_bw)),
            ],
            dtype=np.float32,
        )

    @staticmethod
    def _compute_trend(time_ms: np.ndarray, throughput: np.ndarray) -> float:
        """
        Compute the slope of a linear regression (throughput vs time).
        Returns 0.0 if insufficient data points.
        """
        n = time_ms.size
        if n < 2:
            return 0.0
        # Normalize time to avoid large numbers
        t = (time_ms - time_ms[0]) / 1000.0  # convert to seconds
        t_mean = np.mean(t)
        tp_mean = np.mean(throughput)
        denom = np.sum((t - t_mean) ** 2)
        if denom < 1e-9:
            return 0.0
        slope = np.sum((t - t_mean) * (throughput - tp_mean)) / denom
        return float(slope)
