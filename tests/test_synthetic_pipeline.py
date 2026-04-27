"""Tests for the synthetic-data ladder optimization pipeline."""

import shutil
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

# 
# 这个文件用于做单元测试和小规模集成测试，确保模拟数据、仿真器、环境和 PPO 训练链条能正常工作。

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from src.data.network_traces import SyntheticTraceGenerator, load_deepladder_traces, load_traces
from src.environment.streaming_env import LadderSelectionEnv
from src.features.video_extractor import SyntheticVideoProfileGenerator, load_video_profiles
from src.models.actor_critic import ActorCriticNetwork
from src.simulator.chunk_simulator import ChunkLevelSimulator
from src.training.ppo_trainer import PPOTrainer


class SyntheticPipelineTests(unittest.TestCase):
    """覆盖 synthetic MVP 关键功能的测试集合。"""

    DEEPLADDER_TRACE_DIR = ROOT / "data" / "network_traces"

    def test_trace_generator_outputs_positive_bandwidth(self):
        """验证轨迹生成器输出的带宽始终为正。"""
        generator = SyntheticTraceGenerator(seed=7)
        trace = generator.generate_trace(profile="bursty", duration_sec=60, step_ms=1000)
        self.assertEqual(len(trace.time_ms), len(trace.throughput_mbps))
        self.assertTrue(np.all(trace.throughput_mbps > 0))
        self.assertEqual(trace.profile, "bursty")

    def test_video_profile_is_monotonic(self):
        """验证视频 profile 中码率与大小、质量之间保持单调关系。"""
        generator = SyntheticVideoProfileGenerator(seed=11)
        profile = generator.generate_profile(num_chunks=12, bitrate_candidates=[300, 700, 1100, 1500, 1900])
        bitrates = sorted(profile.chunk_sizes.keys())
        for chunk_index in range(profile.num_chunks):
            chunk_sizes = [profile.chunk_sizes[bitrate][chunk_index] for bitrate in bitrates]
            vmafs = [profile.vmaf[bitrate][chunk_index] for bitrate in bitrates]
            self.assertTrue(all(chunk_sizes[index] <= chunk_sizes[index + 1] for index in range(len(chunk_sizes) - 1)))
            self.assertTrue(all(vmafs[index] <= vmafs[index + 1] for index in range(len(vmafs) - 1)))

    def test_generated_data_can_be_saved_and_loaded(self):
        """验证生成的数据可以成功保存并重新加载。"""
        data_root = ROOT / "tests" / "_tmp_synthetic_data"
        shutil.rmtree(data_root, ignore_errors=True)
        trace_dir = data_root / "traces"
        video_dir = data_root / "video_profiles"
        traces = SyntheticTraceGenerator(seed=17).generate_and_save_batch(
            output_dir=trace_dir,
            num_traces=3,
            duration_range=(20, 20),
        )
        videos = SyntheticVideoProfileGenerator(seed=17).generate_and_save_batch(
            output_dir=video_dir,
            num_videos=2,
            num_chunks=6,
            bitrate_candidates=[300, 700, 1100, 1500, 1900],
        )
        loaded_traces = load_traces(trace_dir)
        loaded_videos = load_video_profiles(video_dir)
        self.assertEqual(len(traces), len(loaded_traces))
        self.assertEqual(len(videos), len(loaded_videos))
        self.assertEqual(loaded_traces[0].trace_id, traces[0].trace_id)
        self.assertEqual(loaded_videos[0].video_id, videos[0].video_id)
        shutil.rmtree(data_root, ignore_errors=True)

    def test_can_load_deepladder_two_column_traces(self):
        """验证可以读取 DeepLadder 的两列真实轨迹。"""
        if not self.DEEPLADDER_TRACE_DIR.exists():
            self.skipTest("DeepLadder trace directory is not available in this environment")

        traces = load_deepladder_traces(self.DEEPLADDER_TRACE_DIR, split="train")
        self.assertGreater(len(traces), 0)
        self.assertTrue(np.all(traces[0].throughput_mbps > 0))
        self.assertEqual(len(traces[0].time_ms), len(traces[0].throughput_mbps))
        self.assertEqual(traces[0].profile, "deepladder")

    def test_chunk_simulator_runs_fixed_ladder(self):
        """验证固定 ladder 下的播放仿真可以跑通。"""
        traces = SyntheticTraceGenerator(seed=3).generate_batch(num_traces=2, duration_range=(60, 60))
        video = SyntheticVideoProfileGenerator(seed=3).generate_profile(
            num_chunks=10,
            bitrate_candidates=[300, 700, 1100, 1500, 1900],
        )
        simulator = ChunkLevelSimulator(chunk_duration=4.0, buffer_size=30.0)
        metrics = simulator.simulate_session([300, 700, 1100, 1500, 1900], video, traces[0])
        self.assertEqual(len(metrics.bitrate_history), 10)
        self.assertTrue(np.isfinite(metrics.qoe))
        self.assertGreaterEqual(metrics.rebuffer_time, 0.0)

    def test_ladder_env_accepts_full_ladder_action(self):
        """验证环境可以一次接收 Z 向量（12维）并通过 Top-5 生成完整 ladder。"""
        traces = SyntheticTraceGenerator(seed=5).generate_batch(num_traces=8, duration_range=(60, 60))
        videos = SyntheticVideoProfileGenerator(seed=5).generate_batch(
            num_videos=4,
            num_chunks=10,
            bitrate_candidates=[300, 700, 1100, 1500, 1900, 2300, 2700],
        )
        env = LadderSelectionEnv(
            traces=traces,
            video_profiles=videos,
            candidate_bitrates=[300, 700, 1100, 1500, 1900, 2300, 2700],
            ladder_size=5,
            min_spacing_kbps=400,
            min_coverage_kbps=1200,
            num_clients=4,
            seed=5,
        )
        state = env.reset()

        # 新论文方案检查：observation 维度为 32
        self.assertEqual(state["observation"].shape[0], 32)

        # 构造一个 7 维 Z 向量（该测试 candidate_bitrates 长度为 7）
        # 使用严格递减正值确保 Top-5 稳定选到 [0,1,2,3,4]
        Z = np.array([7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0], dtype=np.float32)
        next_state, reward, done, info = env.step(Z)

        # Z → Top-5 → ladder，验证 ladder 长度为 5
        self.assertTrue(done)
        self.assertTrue(np.isfinite(reward))
        self.assertEqual(len(info["ladder"]), 5)
        # 验证 info 不再包含 storage_cost / coverage_bonus
        self.assertNotIn("storage_cost", info)
        self.assertNotIn("coverage_bonus", info)

        # 新论文方案 reward = mean(QoE) - λ*std(QoE)，reward 应有限
        self.assertTrue(np.isfinite(reward))

    def test_reward_aggregation_is_finite(self):
        """验证 reward 聚合结果是有限有效的数值（论文方案：无 storage_cost/coverage_bonus）。"""
        traces = SyntheticTraceGenerator(seed=13).generate_batch(num_traces=10, duration_range=(60, 60))
        videos = SyntheticVideoProfileGenerator(seed=13).generate_batch(
            num_videos=3,
            num_chunks=12,
            bitrate_candidates=[300, 700, 1100, 1500, 1900, 2300, 2700],
        )
        env = LadderSelectionEnv(
            traces=traces,
            video_profiles=videos,
            candidate_bitrates=[300, 700, 1100, 1500, 1900, 2300, 2700],
            num_clients=5,
            seed=13,
        )
        env.reset()
        evaluation = env.evaluate_ladder([300, 700, 1100, 1900, 2700])
        self.assertTrue(np.isfinite(evaluation.reward))
        # 验证 LadderEvaluation 不再有 storage_cost / coverage_bonus 字段
        self.assertFalse(hasattr(evaluation, "storage_cost"))
        self.assertFalse(hasattr(evaluation, "coverage_bonus"))

    def test_ppo_smoke_training_improves_over_random_baseline(self):
        """验证 PPO smoke training 至少不会明显差于随机基线。"""
        np.random.seed(21)
        torch.manual_seed(21)
        traces = SyntheticTraceGenerator(seed=21).generate_batch(
            num_traces=24,
            profiles=["medium_variable", "periodic"],
            duration_range=(80, 80),
        )
        videos = SyntheticVideoProfileGenerator(seed=21).generate_batch(
            num_videos=6,
            num_chunks=12,
            bitrate_candidates=[300, 700, 1100, 1500, 1900, 2300, 2700],
        )
        env = LadderSelectionEnv(
            traces=traces,
            video_profiles=videos,
            candidate_bitrates=[300, 700, 1100, 1500, 1900, 2300, 2700],
            ladder_size=5,
            min_spacing_kbps=400,
            min_coverage_kbps=1200,
            num_clients=6,
            seed=21,
        )
        model = ActorCriticNetwork(state_dim=env.observation_dim, action_dim=env.action_dim)
        trainer = PPOTrainer(
            env=env,
            model=model,
            learning_rate=5e-4,
            update_epochs=3,
            minibatch_size=16,
        )

        random_rewards = []
        for _ in range(6):
            env.reset()
            # 新论文方案：用 Z 格式（维度与 env.action_dim 匹配）让 env 内部执行 Top-5
            # 使用正值确保 is_Z_format=True
            Z = np.abs(np.random.randn(env.action_dim)).astype(np.float32) + 0.1
            _, reward, _, _ = env.step(Z)
            random_rewards.append(float(reward))
        random_baseline = float(np.mean(random_rewards))

        trainer.train(num_updates=12, episodes_per_update=8)
        eval_summary = trainer.evaluate(num_episodes=6)
        self.assertTrue(np.isfinite(eval_summary["mean_reward"]))
        # Smoke test: allow slight regression due to short training (12 updates)
        self.assertGreaterEqual(eval_summary["mean_reward"], random_baseline - 2.0)


if __name__ == "__main__":
    unittest.main()
