"""
带宽对数分箱模块

核心思想：
- 使用对数刻度的分箱来表示带宽分布
- 优势：
  1. 对网络升级（4G→5G）的适应性强
  2. 降低对极端值的敏感度
  3. 符合Weber-Fechner定律（感知与对数成正比）
  4. 计算效率高，适合RL状态空间

参考文献：
- Weber-Fechner Law: S = k * log(I)
- DeepLadder论文中的带宽分箱方法
"""

import numpy as np
from typing import List, Tuple, Dict
import json

# 
# 这个文件负责把连续带宽样本转换成离散分布特征，
# 供环境状态向量直接使用。


class LogarithmicBandwidthBinner:
    """
    对数分箱带宽统计器

    将连续的带宽采样值转换为离散的概率分布

    示例：
        输入带宽: [1.2, 5.6, 0.8, 12.3, 3.2, 0.5] Mbps
        分箱边界: [0.0, 0.5, 1, 2, 4, 8, 16, 32] Mbps

        分箱结果:
        - Bin 1 (0-0.5 Mbps): [0.5] → 1/6 = 0.17
        - Bin 2 (0.5-1 Mbps): [0.8] → 1/6 = 0.17
        - Bin 3 (1-2 Mbps): [1.2] → 1/6 = 0.17
        - Bin 4 (2-4 Mbps): [3.2] → 1/6 = 0.17
        - Bin 5 (4-8 Mbps): [5.6] → 1/6 = 0.17
        - Bin 6 (8-16 Mbps): [12.3] → 1/6 = 0.17
        - Bin 7 (16-32 Mbps): [] → 0
        - Bin 8 (>32 Mbps): [] → 0

        概率分布: [0.17, 0.17, 0.17, 0.17, 0.17, 0.17, 0.00, 0.00]
    """

    def __init__(self,
                 bin_edges: List[float] = None,
                 use_log_scale: bool = True):
        """
        Args:
            bin_edges: 分箱边界值（Mbps）
                       默认: [0.0, 0.5, 1, 2, 4, 8, 16, 32] Mbps（共 8 个区间）
                       覆盖范围: 0 到 32Mbps 及以上
            use_log_scale: 是否使用对数分箱
        """
        if bin_edges is None:
            # 论文方案固定边界：9 个边界点定义 8 个区间
            # [0, 0.5), [0.5, 1), [1, 2), [2, 4), [4, 8), [8, 16), [16, 32), [32, +∞)
            self.bin_edges = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, float("inf")]
        else:
            self.bin_edges = sorted(bin_edges)

        self.n_bins = len(self.bin_edges) - 1
        self.use_log_scale = use_log_scale

        # 预计算归一化的边界
        if use_log_scale:
            # 找最后一个有限边界进行归一化
            finite_edges = [e for e in self.bin_edges if e > 0 and np.isfinite(e)]
            last_finite = float(finite_edges[-1]) if finite_edges else 1.0
            last_log = np.log(last_finite)
            # 对每个边界安全地计算 log（避免 log(0) 警告）
            raw = np.full(len(self.bin_edges), -np.inf, dtype=np.float64)
            edge_arr = np.array(self.bin_edges, dtype=np.float64)
            raw[edge_arr > 0] = np.log(edge_arr[edge_arr > 0])
            norm = np.where(np.isfinite(raw), raw / last_log, 1.0)
            # edge=0.0 → log(0)=-inf → 归一化后为 -inf → 替换为 0.0（首边界）
            norm = np.where(np.isfinite(raw) & (raw > -np.inf), norm, 0.0)
            self.normalized_edges = norm.astype(np.float32)
        else:
            self.normalized_edges = np.array(self.bin_edges) / self.bin_edges[-1]

    def compute_distribution(self,
                          bandwidth_samples: np.ndarray) -> np.ndarray:
        """
        计算带宽的概率分布

        Args:
            bandwidth_samples: 带宽样本数组（Mbps）

        Returns:
            prob_dist: 每个区间的概率 [p1, p2, ..., pn]
                      满足 sum(prob_dist) = 1.0
        """
        if len(bandwidth_samples) == 0:
            return np.zeros(self.n_bins)

        # 统计每个区间的样本数
        hist, _ = np.histogram(bandwidth_samples, bins=self.bin_edges)

        # 计算概率
        total_samples = len(bandwidth_samples)
        prob_dist = hist / total_samples

        return prob_dist

    def get_state_vector(self,
                       bandwidth_samples: np.ndarray,
                       include_edges: bool = True) -> np.ndarray:
        """
        获取作为RL状态的向量表示

        Args:
            bandwidth_samples: 带宽样本数组
            include_edges: 是否包含分箱边界在状态中

        Returns:
            state_vector: 状态向量
                如果 include_edges=True: [edge1, prob1, edge2, prob2, ...]
                如果 include_edges=False: [prob1, prob2, ..., probn]
        """
        prob_dist = self.compute_distribution(bandwidth_samples)

        if include_edges:
            # 拼接边界和概率
            # 格式: [边界1, 概率1, 边界2, 概率2, ...]
            state = []
            for i in range(self.n_bins):
                state.extend([self.normalized_edges[i], prob_dist[i]])
            state = np.array(state)
        else:
            # 只返回概率分布
            state = prob_dist

        return state.astype(np.float32)

    def get_bin_indices(self,
                     bandwidth_samples: np.ndarray) -> np.ndarray:
        """
        获取每个样本所属的分箱索引

        用于one-hot编码或其他处理

        Args:
            bandwidth_samples: 带宽样本数组

        Returns:
            bin_indices: 每个样本的分箱索引（0到n_bins-1）
        """
        bin_indices = np.digitize(bandwidth_samples, bins=self.bin_edges) - 1
        # digitize返回1-based索引，需要减1
        # 修正边界情况
        bin_indices = np.clip(bin_indices, 0, self.n_bins - 1)

        return bin_indices

    def get_bin_counts(self,
                    bandwidth_samples: np.ndarray) -> Dict[int, int]:
        """
        获取每个分箱的样本数量

        Args:
            bandwidth_samples: 带宽样本数组

        Returns:
            bin_counts: {分箱索引: 样本数量}
        """
        bin_indices = self.get_bin_indices(bandwidth_samples)
        unique, counts = np.unique(bin_indices, return_counts=True)
        return dict(zip(unique, counts))

    def get_statistics(self,
                    bandwidth_samples: np.ndarray) -> Dict:
        """
        获取分箱统计信息

        Args:
            bandwidth_samples: 带宽样本数组

        Returns:
            stats: 统计信息字典
        """
        prob_dist = self.compute_distribution(bandwidth_samples)

        stats = {
            'distribution': prob_dist,
            'mean_prob': np.mean(prob_dist),
            'entropy': -np.sum(prob_dist * np.log(prob_dist + 1e-10)),  # 香农熵
            'dominant_bin': int(np.argmax(prob_dist)),
            'sparsity': np.sum(prob_dist < 0.05) / self.n_bins  # 稀疏度
        }

        return stats


class AdaptiveBandwidthBinner:
    """
    自适应带宽分箱器

    根据数据动态调整分箱边界

    优势：
    - 适应不同的网络环境（如5G的高带宽）
    - 减少固定边界的不适应性
    """

    def __init__(self,
                 n_bins: int = 6,
                 percentile_mode: bool = True):
        """
        Args:
            n_bins: 分箱数量
            percentile_mode: 是否使用百分位数模式
        """
        self.n_bins = n_bins
        self.percentile_mode = percentile_mode
        self.bin_edges = None

    def fit(self, bandwidth_samples: np.ndarray):
        """
        根据数据拟合分箱边界

        Args:
            bandwidth_samples: 用于计算边界的带宽样本
        """
        if self.percentile_mode:
            # 使用等间隔的百分位数作为边界
            percentiles = np.linspace(0, 100, self.n_bins + 1)
            self.bin_edges = np.percentile(bandwidth_samples, percentiles)
        else:
            # 使用k-means聚类
            from sklearn.cluster import KMeans
            kmeans = KMeans(n_clusters=self.n_bins, random_state=42)
            kmeans.fit(bandwidth_samples.reshape(-1, 1))

            # 排序聚类中心作为边界
            centers = np.sort(kmeans.cluster_centers_.flatten())

            # 边界在聚类中心之间
            self.bin_edges = np.zeros(self.n_bins + 1)
            self.bin_edges[0] = np.min(bandwidth_samples) * 0.5
            for i in range(self.n_bins):
                if i == self.n_bins - 1:
                    self.bin_edges[i + 1] = np.max(bandwidth_samples) * 1.5
                else:
                    self.bin_edges[i + 1] = (centers[i] + centers[i + 1]) / 2

    def get_state_vector(self,
                       bandwidth_samples: np.ndarray,
                       window_size: int = 100) -> np.ndarray:
        """
        获取状态向量（包含历史趋势）

        Args:
            bandwidth_samples: 带宽样本数组
            window_size: 历史窗口大小

        Returns:
            state: 包含当前分布和历史趋势的状态
        """
        # 当前窗口的分布
        current_window = bandwidth_samples[-window_size:]
        current_dist = self.compute_distribution(current_window)

        # 历史趋势（简单斜率）
        if len(bandwidth_samples) >= window_size * 2:
            prev_window = bandwidth_samples[-2*window_size:-window_size]
            prev_mean = np.mean(prev_window)
            current_mean = np.mean(current_window)
            trend = (current_mean - prev_mean) / (prev_mean + 1e-6)
        else:
            trend = 0.0

        # 拼接状态
        state = np.concatenate([current_dist, [trend]])

        return state.astype(np.float32)

    def compute_distribution(self, bandwidth_samples: np.ndarray) -> np.ndarray:
        """计算概率分布"""
        if self.bin_edges is None:
            # 如果没有边界，使用论文方案默认 8-bin 边界（9 个边界点）
            self.bin_edges = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, float("inf")]

        hist, _ = np.histogram(bandwidth_samples, bins=self.bin_edges)
        prob_dist = hist / len(bandwidth_samples)
        return prob_dist


# ============================================================================
# 可视化工具
# ============================================================================

def plot_binning_example(binner: LogarithmicBandwidthBinner,
                       bandwidth_samples: np.ndarray):
    """
    绘制分箱示例图

    帮助理解分箱的工作原理
    """
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 左图：带宽分布直方图
    axes[0].hist(bandwidth_samples, bins=binner.bin_edges,
                 alpha=0.7, edgecolor='black')
    axes[0].set_xlabel('Bandwidth (Mbps)')
    axes[0].set_ylabel('Count')
    axes[0].set_title('Bandwidth Distribution')

    # 添加分箱边界线
    for edge in binner.bin_edges:
        axes[0].axvline(x=edge, color='red',
                       linestyle='--', alpha=0.5)

    # 右图：概率分布
    prob_dist = binner.compute_distribution(bandwidth_samples)
    x = np.arange(len(prob_dist))
    axes[1].bar(x, prob_dist, alpha=0.7, edgecolor='black')
    axes[1].set_xlabel('Bin Index')
    axes[1].set_ylabel('Probability')
    axes[1].set_title('Probability Distribution')

    # 添加分箱标签
    for i, edge in enumerate(binner.bin_edges[:-1]):
        next_edge = binner.bin_edges[i + 1]
        label = f"{edge}-{next_edge} Mbps"
        axes[1].text(i, prob_dist[i] + 0.02, label,
                   ha='center', fontsize=9)

    plt.tight_layout()
    return fig


# ============================================================================
# 测试代码
# ============================================================================

if __name__ == '__main__':
    print("=" * 60)
    print("Bandwidth Binning Module - Test")
    print("=" * 60)

    # 生成测试数据
    np.random.seed(42)
    n_samples = 1000

    # 混合分布的网络带宽
    low_bw = np.random.uniform(0.5, 2, int(n_samples * 0.3))
    mid_bw = np.random.uniform(2, 8, int(n_samples * 0.5))
    high_bw = np.random.uniform(8, 20, int(n_samples * 0.2))
    bandwidth_samples = np.concatenate([low_bw, mid_bw, high_bw])
    np.random.shuffle(bandwidth_samples)

    # 测试对数分箱
    print("\n📊 Testing Logarithmic Bandwidth Binning")
    binner = LogarithmicBandwidthBinner()

    # 计算分布
    prob_dist = binner.compute_distribution(bandwidth_samples)
    print(f"Probability Distribution: {prob_dist}")
    print(f"Sum: {np.sum(prob_dist):.4f}")

    # 获取状态向量
    state = binner.get_state_vector(bandwidth_samples)
    print(f"State Vector Shape: {state.shape}")

    # 获取统计信息
    stats = binner.get_statistics(bandwidth_samples)
    print(f"\n📈 Statistics:")
    print(f"  Dominant Bin: {stats['dominant_bin']}")
    print(f"  Entropy: {stats['entropy']:.3f}")
    print(f"  Sparsity: {stats['sparsity']:.3f}")

    # 测试自适应分箱
    print("\n🔄 Testing Adaptive Binning")
    adaptive_binner = AdaptiveBandwidthBinner(n_bins=6)
    adaptive_binner.fit(bandwidth_samples)
    print(f"Adaptive Bin Edges: {adaptive_binner.bin_edges}")

    # 可视化
    print("\n📈 Generating visualization...")
    fig = plot_binning_example(binner, bandwidth_samples)
    fig.savefig('binning_example.png', dpi=150)
    print("✅ Saved binning example to binning_example.png")

    print("\n" + "=" * 60)
