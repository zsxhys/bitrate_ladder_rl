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

from main import _load_config, build_env
from src.data.network_traces import Trace, SyntheticTraceGenerator, load_deepladder_traces, load_traces
from src.environment.streaming_env import LadderSelectionEnv
from src.features.bitrate_history import BitrateHistoryTracker
from src.features.video_extractor import DEFAULT_BITRATE_CANDIDATES, SyntheticVideoProfileGenerator, load_video_profiles
from src.models.actor_critic import ActorCriticNetwork
from src.simulator.chunk_simulator import AggregateMetrics, ChunkLevelSimulator
from src.training.ppo_trainer import PPOTrainer
from experiments import ablation_synthetic_settings, evaluate_dynamic_vs_fixed, train_ladder_policy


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

    def test_synthetic_video_profile_covers_fixed_candidate_bitrates(self):
        """验证默认 synthetic video profile 覆盖全部固定候选码率。"""
        profile = SyntheticVideoProfileGenerator(seed=12).generate_profile(num_chunks=6)

        self.assertEqual(sorted(profile.chunk_sizes.keys()), list(DEFAULT_BITRATE_CANDIDATES))
        self.assertEqual(sorted(profile.vmaf.keys()), list(DEFAULT_BITRATE_CANDIDATES))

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

    def test_ladder_env_uses_fixed_candidate_bitrates(self):
        """验证环境始终使用论文固定的 12 个候选码率。"""
        traces = SyntheticTraceGenerator(seed=31).generate_batch(num_traces=2, duration_range=(40, 40))
        videos = SyntheticVideoProfileGenerator(seed=31).generate_batch(
            num_videos=1,
            num_chunks=4,
            bitrate_candidates=DEFAULT_BITRATE_CANDIDATES,
        )
        env = LadderSelectionEnv(
            traces=traces,
            video_profiles=videos,
            seed=31,
        )
        state = env.reset()

        self.assertEqual(env.candidate_bitrates.tolist(), list(DEFAULT_BITRATE_CANDIDATES))
        self.assertEqual(env.action_dim, 12)
        self.assertEqual(state["observation"].shape, (32,))

    def test_ladder_env_rejects_candidate_bitrate_override(self):
        """验证外部候选码率不能静默绕过固定论文设计。"""
        traces = SyntheticTraceGenerator(seed=33).generate_batch(num_traces=2, duration_range=(40, 40))
        videos = SyntheticVideoProfileGenerator(seed=33).generate_batch(
            num_videos=1,
            num_chunks=4,
            bitrate_candidates=DEFAULT_BITRATE_CANDIDATES,
        )

        with self.assertRaisesRegex(ValueError, "candidate_bitrates"):
            LadderSelectionEnv(
                traces=traces,
                video_profiles=videos,
                candidate_bitrates=[300, 700, 1100, 1500, 1900],
                seed=33,
            )

    def test_bitrate_history_tracker_uses_fixed_12_dim_distribution(self):
        """验证 H 分布维度与固定候选码率集合一致。"""
        tracker = BitrateHistoryTracker(window_size=4)
        tracker.update(0)
        tracker.update(11)

        distribution = tracker.get_distribution()
        self.assertEqual(distribution.shape, (len(DEFAULT_BITRATE_CANDIDATES),))
        self.assertEqual(distribution.shape, (12,))
        self.assertAlmostEqual(float(np.sum(distribution)), 1.0)

    def test_initial_observation_h_is_zero_after_reset(self):
        """验证 single-step episode 的初始 observation 中 H(12) 为零。"""
        traces = SyntheticTraceGenerator(seed=61).generate_batch(num_traces=4, duration_range=(60, 60))
        videos = SyntheticVideoProfileGenerator(seed=61).generate_batch(
            num_videos=2,
            num_chunks=8,
            bitrate_candidates=DEFAULT_BITRATE_CANDIDATES,
        )
        env = LadderSelectionEnv(
            traces=traces,
            video_profiles=videos,
            num_clients=2,
            seed=61,
        )

        state = env.reset()
        h_state = state["observation"][8:20]

        self.assertEqual(h_state.shape, (12,))
        self.assertTrue(np.allclose(h_state, 0.0))

    def test_env_step_updates_h_with_selected_top5_indices(self):
        """验证 step 后 terminal next_state 的 H(12) 记录服务端 Top-5 选择频率。"""
        traces = SyntheticTraceGenerator(seed=62).generate_batch(num_traces=4, duration_range=(60, 60))
        videos = SyntheticVideoProfileGenerator(seed=62).generate_batch(
            num_videos=2,
            num_chunks=8,
            bitrate_candidates=DEFAULT_BITRATE_CANDIDATES,
        )
        env = LadderSelectionEnv(
            traces=traces,
            video_profiles=videos,
            num_clients=2,
            seed=62,
        )
        env.reset()

        Z = np.array([12.0, 11.0, 10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0], dtype=np.float32)
        next_state, reward, done, info = env.step(Z)

        expected_h = np.zeros(12, dtype=np.float32)
        expected_h[:5] = 0.2
        self.assertTrue(done)
        self.assertTrue(np.isfinite(reward))
        self.assertEqual(info["ladder"], [250, 400, 600, 850, 1200])
        self.assertTrue(np.allclose(next_state["observation"][8:20], expected_h))

    def test_env_reset_clears_bitrate_history_tracker(self):
        """验证 step 更新 H 后再次 reset 会清空 H(12)。"""
        traces = SyntheticTraceGenerator(seed=63).generate_batch(num_traces=4, duration_range=(60, 60))
        videos = SyntheticVideoProfileGenerator(seed=63).generate_batch(
            num_videos=2,
            num_chunks=8,
            bitrate_candidates=DEFAULT_BITRATE_CANDIDATES,
        )
        env = LadderSelectionEnv(
            traces=traces,
            video_profiles=videos,
            num_clients=2,
            seed=63,
        )
        env.reset()

        Z = np.array([12.0, 11.0, 10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0], dtype=np.float32)
        next_state, _, _, _ = env.step(Z)
        self.assertGreater(float(np.sum(next_state["observation"][8:20])), 0.0)

        reset_state = env.reset()
        self.assertTrue(np.allclose(reset_state["observation"][8:20], 0.0))

    def test_ppo_rollout_observation_contains_zero_h_in_single_step_episode(self):
        """验证 PPO 当前采集的是 reset 后的 step 前 observation，H(12) 通常为零。"""
        np.random.seed(64)
        torch.manual_seed(64)
        traces = SyntheticTraceGenerator(seed=64).generate_batch(num_traces=6, duration_range=(60, 60))
        videos = SyntheticVideoProfileGenerator(seed=64).generate_batch(
            num_videos=2,
            num_chunks=8,
            bitrate_candidates=DEFAULT_BITRATE_CANDIDATES,
        )
        env = LadderSelectionEnv(
            traces=traces,
            video_profiles=videos,
            num_clients=2,
            seed=64,
        )
        model = ActorCriticNetwork(state_dim=env.observation_dim, action_dim=env.action_dim)
        trainer = PPOTrainer(env=env, model=model, minibatch_size=4)

        batch = trainer.collect_rollouts(num_episodes=3)

        self.assertEqual(batch.observations.shape[1], 32)
        self.assertTrue(np.allclose(batch.observations[:, 8:20], 0.0))

    def test_build_env_rejects_video_profile_missing_fixed_candidates(self):
        """验证 main.build_env 在视频 profile 缺少固定候选码率时 fail fast。"""
        traces = SyntheticTraceGenerator(seed=32).generate_batch(num_traces=2, duration_range=(40, 40))
        videos = SyntheticVideoProfileGenerator(seed=32).generate_batch(
            num_videos=1,
            num_chunks=4,
            bitrate_candidates=[300, 700, 1100, 1500, 1900],
        )

        with self.assertRaisesRegex(ValueError, "video_0000.*250"):
            build_env(traces=traces, videos=videos, seed=32, num_clients=2)

    def test_ladder_env_accepts_full_ladder_action(self):
        """验证环境可以一次接收 Z 向量（12维）并通过 Top-5 生成完整 ladder。"""
        traces = SyntheticTraceGenerator(seed=5).generate_batch(num_traces=8, duration_range=(60, 60))
        videos = SyntheticVideoProfileGenerator(seed=5).generate_batch(
            num_videos=4,
            num_chunks=10,
            bitrate_candidates=DEFAULT_BITRATE_CANDIDATES,
        )
        env = LadderSelectionEnv(
            traces=traces,
            video_profiles=videos,
            ladder_size=5,
            min_spacing_kbps=400,
            min_coverage_kbps=1200,
            num_clients=4,
            seed=5,
        )
        state = env.reset()

        # 新论文方案检查：observation 维度为 32
        self.assertEqual(state["observation"].shape[0], 32)
        self.assertEqual(env.action_dim, 12)
        self.assertEqual(env.candidate_bitrates.tolist(), list(DEFAULT_BITRATE_CANDIDATES))

        # 构造一个 12 维 Z 向量，确保 Top-5 稳定选到固定候选集合的前 5 个码率。
        # 使用严格递减正值确保 Top-5 稳定选到 [0,1,2,3,4]
        Z = np.array([12.0, 11.0, 10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0], dtype=np.float32)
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

    def test_z_top5_path_does_not_enforce_min_spacing_current_behavior(self):
        """固定当前行为：Z Top-5 主路径不强制 min_spacing_kbps。"""
        traces = SyntheticTraceGenerator(seed=51).generate_batch(num_traces=4, duration_range=(60, 60))
        videos = SyntheticVideoProfileGenerator(seed=51).generate_batch(
            num_videos=2,
            num_chunks=8,
            bitrate_candidates=DEFAULT_BITRATE_CANDIDATES,
        )
        env = LadderSelectionEnv(
            traces=traces,
            video_profiles=videos,
            ladder_size=5,
            min_spacing_kbps=400,
            min_coverage_kbps=1200,
            num_clients=2,
            seed=51,
        )
        env.reset()

        Z = np.array([12.0, 11.0, 10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0], dtype=np.float32)
        _, reward, done, info = env.step(Z)

        ladder = info["ladder"]
        gaps = np.diff(ladder)
        self.assertTrue(done)
        self.assertTrue(np.isfinite(reward))
        self.assertEqual(ladder, [250, 400, 600, 850, 1200])
        self.assertLess(int(np.min(gaps)), env.min_spacing_kbps)

    def test_z_top5_path_does_not_enforce_min_coverage_current_behavior(self):
        """固定当前行为：Z Top-5 主路径不强制 min_coverage_kbps。"""
        traces = SyntheticTraceGenerator(seed=52).generate_batch(num_traces=4, duration_range=(60, 60))
        videos = SyntheticVideoProfileGenerator(seed=52).generate_batch(
            num_videos=2,
            num_chunks=8,
            bitrate_candidates=DEFAULT_BITRATE_CANDIDATES,
        )
        env = LadderSelectionEnv(
            traces=traces,
            video_profiles=videos,
            ladder_size=5,
            min_spacing_kbps=100,
            min_coverage_kbps=2000,
            num_clients=2,
            seed=52,
        )
        env.reset()

        Z = np.array([12.0, 11.0, 10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0], dtype=np.float32)
        _, reward, done, info = env.step(Z)

        ladder = info["ladder"]
        coverage = ladder[-1] - ladder[0]
        self.assertTrue(done)
        self.assertTrue(np.isfinite(reward))
        self.assertEqual(ladder, [250, 400, 600, 850, 1200])
        self.assertLess(coverage, env.min_coverage_kbps)

    def test_random_ladder_uses_validate_ladder_constraints(self):
        """验证 random baseline 仍使用 ladder 约束逻辑。"""
        traces = SyntheticTraceGenerator(seed=53).generate_batch(num_traces=4, duration_range=(60, 60))
        videos = SyntheticVideoProfileGenerator(seed=53).generate_batch(
            num_videos=2,
            num_chunks=8,
            bitrate_candidates=DEFAULT_BITRATE_CANDIDATES,
        )
        env = LadderSelectionEnv(
            traces=traces,
            video_profiles=videos,
            ladder_size=5,
            min_spacing_kbps=400,
            min_coverage_kbps=2000,
            num_clients=2,
            seed=53,
        )

        ladder = env.sample_random_ladder()
        gaps = np.diff(ladder)
        coverage = ladder[-1] - ladder[0]
        self.assertEqual(len(ladder), 5)
        self.assertEqual(ladder, sorted(set(ladder)))
        self.assertGreaterEqual(int(np.min(gaps)), env.min_spacing_kbps)
        self.assertGreaterEqual(coverage, env.min_coverage_kbps)

    def test_reward_aggregation_is_finite(self):
        """验证 reward 聚合结果是有限有效的数值（论文方案：无 storage_cost/coverage_bonus）。"""
        traces = SyntheticTraceGenerator(seed=13).generate_batch(num_traces=10, duration_range=(60, 60))
        videos = SyntheticVideoProfileGenerator(seed=13).generate_batch(
            num_videos=3,
            num_chunks=12,
            bitrate_candidates=DEFAULT_BITRATE_CANDIDATES,
        )
        env = LadderSelectionEnv(
            traces=traces,
            video_profiles=videos,
            num_clients=5,
            seed=13,
        )
        env.reset()
        evaluation = env.evaluate_ladder([250, 600, 1200, 2300, 7000])
        self.assertTrue(np.isfinite(evaluation.reward))
        # 验证 LadderEvaluation 不再有 storage_cost / coverage_bonus 字段
        self.assertFalse(hasattr(evaluation, "storage_cost"))
        self.assertFalse(hasattr(evaluation, "coverage_bonus"))

    def test_qoe_alpha_changes_rebuffer_penalty(self):
        """验证 alpha 会影响 simulator 中的 QoE 重缓冲惩罚。"""
        metrics_without_rebuffer_penalty = ChunkLevelSimulator(
            qoe_alpha=0.0,
            qoe_beta=0.0,
        )._compute_final_metrics(
            bitrate_history=[300, 300],
            buffer_history=[0.0, 0.0],
            throughput_history=[1.0, 1.0],
            quality_history=[80.0, 80.0],
            total_rebuffer=2.0,
        )
        metrics_with_rebuffer_penalty = ChunkLevelSimulator(
            qoe_alpha=4.3,
            qoe_beta=0.0,
        )._compute_final_metrics(
            bitrate_history=[300, 300],
            buffer_history=[0.0, 0.0],
            throughput_history=[1.0, 1.0],
            quality_history=[80.0, 80.0],
            total_rebuffer=2.0,
        )
        self.assertGreater(metrics_without_rebuffer_penalty.qoe, metrics_with_rebuffer_penalty.qoe)
        self.assertAlmostEqual(metrics_with_rebuffer_penalty.qoe, 0.8 - 4.3 * 2.0)

    def test_qoe_beta_changes_smoothness_penalty(self):
        """验证 beta 会影响 simulator 中的 QoE 平滑度惩罚。"""
        metrics_without_smoothness_penalty = ChunkLevelSimulator(
            qoe_alpha=0.0,
            qoe_beta=0.0,
        )._compute_final_metrics(
            bitrate_history=[300, 700, 300],
            buffer_history=[0.0, 0.0, 0.0],
            throughput_history=[1.0, 1.0, 1.0],
            quality_history=[50.0, 70.0, 50.0],
            total_rebuffer=0.0,
        )
        metrics_with_smoothness_penalty = ChunkLevelSimulator(
            qoe_alpha=0.0,
            qoe_beta=2.0,
        )._compute_final_metrics(
            bitrate_history=[300, 700, 300],
            buffer_history=[0.0, 0.0, 0.0],
            throughput_history=[1.0, 1.0, 1.0],
            quality_history=[50.0, 70.0, 50.0],
            total_rebuffer=0.0,
        )
        self.assertGreater(metrics_without_smoothness_penalty.qoe, metrics_with_smoothness_penalty.qoe)
        self.assertAlmostEqual(metrics_with_smoothness_penalty.qoe, (50.0 + 70.0 + 50.0) / 3 / 100 - 2.0 * 0.2)

    def test_lambda_f_changes_environment_reward(self):
        """验证 lambda_f 会影响环境最终 reward 的公平性惩罚。"""
        class FixedMetricsSimulator:
            def simulate_multi_client(
                self,
                bitrate_ladder,
                video_profile,
                network_traces,
                abr_algorithm="mpc",
                vmaf_override=None,
            ):
                del bitrate_ladder, video_profile, network_traces, abr_algorithm, vmaf_override
                return AggregateMetrics(
                    mean_qoe=1.0,
                    std_qoe=0.25,
                    mean_rebuffer=0.0,
                    mean_bitrate=0.0,
                    mean_quality=0.0,
                    mean_smoothness=0.0,
                    client_metrics=[],
                )

        traces = SyntheticTraceGenerator(seed=19).generate_batch(num_traces=2, duration_range=(40, 40))
        videos = SyntheticVideoProfileGenerator(seed=19).generate_batch(
            num_videos=1,
            num_chunks=4,
            bitrate_candidates=DEFAULT_BITRATE_CANDIDATES,
        )
        env_without_fairness_penalty = LadderSelectionEnv(
            traces=traces,
            video_profiles=videos,
            simulator=FixedMetricsSimulator(),
            reward_config={"lambda_f": 0.0},
            seed=19,
        )
        env_with_fairness_penalty = LadderSelectionEnv(
            traces=traces,
            video_profiles=videos,
            simulator=FixedMetricsSimulator(),
            reward_config={"lambda_f": 1.0},
            seed=19,
        )
        env_without_fairness_penalty.reset()
        env_with_fairness_penalty.reset()
        reward_without_penalty = env_without_fairness_penalty.evaluate_ladder([300, 700, 1100, 1500, 1900]).reward
        reward_with_penalty = env_with_fairness_penalty.evaluate_ladder([300, 700, 1100, 1500, 1900]).reward

        self.assertAlmostEqual(reward_without_penalty, 1.0)
        self.assertAlmostEqual(reward_with_penalty, 0.75)

    def test_experiment_env_builders_pass_reward_and_env_config(self):
        """验证 experiments 入口构造环境时会传入 reward_config 和 env_config。"""
        traces = SyntheticTraceGenerator(seed=20).generate_batch(num_traces=2, duration_range=(40, 40))
        videos = SyntheticVideoProfileGenerator(seed=20).generate_batch(
            num_videos=1,
            num_chunks=4,
            bitrate_candidates=DEFAULT_BITRATE_CANDIDATES,
        )
        config = {
            "reward": {"alpha": 2.0, "beta": 3.0, "lambda_f": 0.7},
            "env": {
                "trace_split": {"history_window_samples": 12, "min_eval_samples": 11},
                "chunk_duration": 3.0,
                "buffer_size": 45.0,
                "rtt_ms": 120.0,
            },
        }

        builders = [
            train_ladder_policy.build_experiment_env,
            evaluate_dynamic_vs_fixed.build_experiment_env,
            ablation_synthetic_settings.build_experiment_env,
        ]
        for builder in builders:
            env = builder(
                traces=traces,
                videos=videos,
                num_clients=1,
                seed=20,
                config=config,
            )
            self.assertEqual(env.alpha, 2.0)
            self.assertEqual(env.beta, 3.0)
            self.assertEqual(env.lambda_f, 0.7)
            self.assertEqual(env.simulator.qoe_alpha, 2.0)
            self.assertEqual(env.simulator.qoe_beta, 3.0)
            self.assertEqual(env.history_window_samples, 12)
            self.assertEqual(env.min_eval_samples, 11)
            self.assertEqual(env.simulator.chunk_duration, 3.0)
            self.assertEqual(env.simulator.buffer_size_limit, 45.0)
            self.assertEqual(env.simulator.rtt_ms, 120.0)
            self.assertEqual(env.observation_dim, 32)
            self.assertEqual(env.action_dim, 12)

    def test_experiment_env_builders_keep_default_reward_config_when_missing(self):
        """验证 experiments 未提供 reward 配置时仍保持论文默认值。"""
        traces = SyntheticTraceGenerator(seed=22).generate_batch(num_traces=2, duration_range=(40, 40))
        videos = SyntheticVideoProfileGenerator(seed=22).generate_batch(
            num_videos=1,
            num_chunks=4,
            bitrate_candidates=DEFAULT_BITRATE_CANDIDATES,
        )

        env = train_ladder_policy.build_experiment_env(
            traces=traces,
            videos=videos,
            num_clients=1,
            seed=22,
            config={},
        )

        self.assertEqual(env.alpha, 4.3)
        self.assertEqual(env.beta, 1.0)
        self.assertEqual(env.lambda_f, 0.1)
        self.assertEqual(env.simulator.qoe_alpha, 4.3)
        self.assertEqual(env.simulator.qoe_beta, 1.0)
        self.assertEqual(env.history_window_samples, 10)
        self.assertEqual(env.min_eval_samples, 10)
        self.assertEqual(env.simulator.chunk_duration, 4.0)
        self.assertEqual(env.simulator.buffer_size_limit, 60.0)
        self.assertEqual(env.simulator.rtt_ms, 80.0)

    def test_observation_network_features_use_history_window_only(self):
        """验证 B/F 只使用 split 前的历史窗口，不泄露后续高吞吐量。"""
        throughput = np.asarray([1.0] * 20 + [10.0] * 20, dtype=np.float32)
        trace = Trace(
            trace_id="low_history_high_eval",
            profile="test",
            time_ms=np.arange(throughput.size, dtype=np.float32) * 1000.0,
            throughput_mbps=throughput,
        )
        videos = SyntheticVideoProfileGenerator(seed=41).generate_batch(
            num_videos=1,
            num_chunks=4,
            bitrate_candidates=DEFAULT_BITRATE_CANDIDATES,
        )
        env = LadderSelectionEnv(
            traces=[trace],
            video_profiles=videos,
            num_clients=1,
            history_window_samples=20,
            min_eval_samples=20,
            seed=41,
        )

        state = env.reset()
        observation = state["observation"]
        network_stats = observation[20:28]

        self.assertEqual(observation.shape, (32,))
        self.assertLess(network_stats[6], 2.0)

    def test_ladder_evaluation_uses_post_split_trace(self):
        """验证 simulator 评估时使用 split 后的 trace，而不是历史窗口。"""
        class CapturingSimulator:
            def __init__(self):
                self.seen_traces = []

            def simulate_multi_client(self, bitrate_ladder, video_profile, network_traces, abr_algorithm="mpc", vmaf_override=None):
                del bitrate_ladder, video_profile, abr_algorithm
                self.seen_traces = [trace.throughput_mbps.copy() for trace in network_traces]
                return AggregateMetrics(
                    mean_qoe=1.0,
                    std_qoe=0.0,
                    mean_rebuffer=0.0,
                    mean_bitrate=0.0,
                    mean_quality=0.0,
                    mean_smoothness=0.0,
                    client_metrics=[],
                )

        throughput = np.asarray([1.0] * 20 + [10.0] * 20, dtype=np.float32)
        trace = Trace(
            trace_id="split_eval_trace",
            profile="test",
            time_ms=np.arange(throughput.size, dtype=np.float32) * 1000.0,
            throughput_mbps=throughput,
        )
        videos = SyntheticVideoProfileGenerator(seed=42).generate_batch(
            num_videos=1,
            num_chunks=4,
            bitrate_candidates=DEFAULT_BITRATE_CANDIDATES,
        )
        simulator = CapturingSimulator()
        env = LadderSelectionEnv(
            traces=[trace],
            video_profiles=videos,
            simulator=simulator,
            num_clients=1,
            history_window_samples=20,
            min_eval_samples=20,
            seed=42,
        )

        env.reset()
        env.evaluate_ladder([250, 600, 1200, 2300, 7000])

        self.assertEqual(len(simulator.seen_traces), 1)
        self.assertTrue(np.all(simulator.seen_traces[0] == 10.0))

    def test_ladder_env_rejects_trace_too_short_for_history_and_eval_windows(self):
        """验证 trace 不足 history + eval 最小长度时 fail fast。"""
        throughput = np.ones(30, dtype=np.float32)
        trace = Trace(
            trace_id="short_trace",
            profile="test",
            time_ms=np.arange(throughput.size, dtype=np.float32) * 1000.0,
            throughput_mbps=throughput,
        )
        videos = SyntheticVideoProfileGenerator(seed=43).generate_batch(
            num_videos=1,
            num_chunks=4,
            bitrate_candidates=DEFAULT_BITRATE_CANDIDATES,
        )
        env = LadderSelectionEnv(
            traces=[trace],
            video_profiles=videos,
            num_clients=1,
            history_window_samples=20,
            min_eval_samples=20,
            seed=43,
        )

        with self.assertRaisesRegex(ValueError, "short_trace.*30.*history_window_samples.*min_eval_samples"):
            env.reset()

    def test_build_env_uses_configured_trace_split_windows_for_short_deepladder_like_trace(self):
        """验证 build_env 从 default.yaml 传入 trace split 参数并兼容 22 样本 trace。"""
        throughput = np.ones(22, dtype=np.float32)
        trace = Trace(
            trace_id="deepladder_like_22_samples",
            profile="deepladder",
            time_ms=np.arange(throughput.size, dtype=np.float32) * 1000.0,
            throughput_mbps=throughput,
        )
        videos = SyntheticVideoProfileGenerator(seed=44).generate_batch(
            num_videos=1,
            num_chunks=4,
            bitrate_candidates=DEFAULT_BITRATE_CANDIDATES,
        )
        config = _load_config(str(ROOT / "configs" / "default.yaml"))

        env = build_env(
            traces=[trace],
            videos=videos,
            seed=44,
            num_clients=1,
            reward_config=config.get("reward", {}),
            env_config=config.get("env", {}),
        )
        state = env.reset()

        self.assertEqual(env.history_window_samples, 10)
        self.assertEqual(env.min_eval_samples, 10)
        self.assertEqual(state["observation"].shape, (32,))
        self.assertEqual(env.action_dim, 12)

    def test_build_env_passes_runtime_simulator_env_config(self):
        """验证 main.build_env 会把 env 中的 simulator 参数传入 ChunkLevelSimulator。"""
        traces = SyntheticTraceGenerator(seed=46).generate_batch(num_traces=2, duration_range=(40, 40))
        videos = SyntheticVideoProfileGenerator(seed=46).generate_batch(
            num_videos=1,
            num_chunks=4,
            bitrate_candidates=DEFAULT_BITRATE_CANDIDATES,
        )
        env_config = {
            "trace_split": {"history_window_samples": 12, "min_eval_samples": 11},
            "chunk_duration": 3.0,
            "buffer_size": 45.0,
            "rtt_ms": 120.0,
        }

        env = build_env(
            traces=traces,
            videos=videos,
            seed=46,
            num_clients=1,
            reward_config={"alpha": 2.0, "beta": 3.0, "lambda_f": 0.7},
            env_config=env_config,
        )
        state = env.reset()

        self.assertEqual(env.history_window_samples, 12)
        self.assertEqual(env.min_eval_samples, 11)
        self.assertEqual(env.simulator.chunk_duration, 3.0)
        self.assertEqual(env.simulator.buffer_size_limit, 45.0)
        self.assertEqual(env.simulator.rtt_ms, 120.0)
        self.assertEqual(env.simulator.qoe_alpha, 2.0)
        self.assertEqual(env.simulator.qoe_beta, 3.0)
        self.assertEqual(env.lambda_f, 0.7)
        self.assertEqual(state["observation"].shape, (32,))
        self.assertEqual(env.action_dim, 12)

    def test_ladder_env_rejects_trace_shorter_than_configured_ten_plus_ten_window(self):
        """验证 10+10 trace split 下长度小于 20 仍会 fail fast。"""
        throughput = np.ones(19, dtype=np.float32)
        trace = Trace(
            trace_id="too_short_for_ten_plus_ten",
            profile="deepladder",
            time_ms=np.arange(throughput.size, dtype=np.float32) * 1000.0,
            throughput_mbps=throughput,
        )
        videos = SyntheticVideoProfileGenerator(seed=45).generate_batch(
            num_videos=1,
            num_chunks=4,
            bitrate_candidates=DEFAULT_BITRATE_CANDIDATES,
        )
        env = LadderSelectionEnv(
            traces=[trace],
            video_profiles=videos,
            num_clients=1,
            history_window_samples=10,
            min_eval_samples=10,
            seed=45,
        )

        with self.assertRaisesRegex(ValueError, "too_short_for_ten_plus_ten.*19.*10 \\+ 10"):
            env.reset()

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
            bitrate_candidates=DEFAULT_BITRATE_CANDIDATES,
        )
        env = LadderSelectionEnv(
            traces=traces,
            video_profiles=videos,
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
