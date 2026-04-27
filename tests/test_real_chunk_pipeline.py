"""
Tests for real chunk pipeline: ChunkProfileLoader, sequential env, and compatibility.
"""

import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.data.network_traces import SyntheticTraceGenerator
from src.environment.streaming_env import LadderSelectionEnv
from src.features.chunk_profile_loader import ChunkProfile, ChunkProfileLoader
from src.simulator.chunk_simulator import ChunkLevelSimulator


def make_chunk_profile_jsonl(path, video_id, num_chunks=30):
    """Write a chunk_profiles.jsonl with num_chunks chunks."""
    lines = []
    for ci in range(num_chunks):
        vmaf = {str(k): 70.0 + i * 2 for i, k in enumerate([250, 400, 600, 850, 1200, 1700, 2300, 3000, 3800, 4700, 5800, 7000])}
        lines.append(json.dumps({
            "video_id": video_id,
            "chunk_id": ci,
            "start_time": ci * 2.0,
            "end_time": (ci + 1) * 2.0,
            "raw_features_v4": [10.0 + ci, 5.0, 8.0, 3.0],
            "features_v4": [ci / 29.0, 0.5, 0.5, 0.5],
            "vmaf_by_bitrate": vmaf,
        }, ensure_ascii=False))
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# ChunkProfileLoader tests
# ---------------------------------------------------------------------------

class TestChunkProfileLoader(unittest.TestCase):
    """Test ChunkProfileLoader for loading and validating chunk profiles."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.jsonl_path = os.path.join(self.temp_dir, "chunk_profiles.jsonl")

    def _write_chunks(self, chunks):
        with open(self.jsonl_path, "w", encoding="utf-8") as f:
            for c in chunks:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")

    def test_load_valid_chunks(self):
        chunks = [
            {
                "video_id": "test_video", "chunk_id": 0,
                "start_time": 0.0, "end_time": 2.0,
                "raw_features_v4": [10.0, 5.0, 8.0, 3.0],
                "features_v4": [0.5, 0.5, 0.5, 0.5],
                "vmaf_by_bitrate": {str(k): 80.0 for k in [250, 400, 600, 850, 1200, 1700, 2300, 3000, 3800, 4700, 5800, 7000]},
            },
            {
                "video_id": "test_video", "chunk_id": 1,
                "start_time": 2.0, "end_time": 4.0,
                "raw_features_v4": [12.0, 6.0, 9.0, 4.0],
                "features_v4": [0.6, 0.6, 0.6, 0.6],
                "vmaf_by_bitrate": {str(k): 85.0 for k in [250, 400, 600, 850, 1200, 1700, 2300, 3000, 3800, 4700, 5800, 7000]},
            },
        ]
        self._write_chunks(chunks)
        loader = ChunkProfileLoader(self.jsonl_path)
        self.assertEqual(loader.get_chunk_count("test_video"), 2)
        self.assertIn("test_video", loader.get_video_ids())

    def test_get_chunk(self):
        chunks = [{
            "video_id": "vid_a", "chunk_id": 0,
            "start_time": 0.0, "end_time": 2.0,
            "raw_features_v4": [1.0, 2.0, 3.0, 4.0],
            "features_v4": [0.1, 0.2, 0.3, 0.4],
            "vmaf_by_bitrate": {str(k): 70.0 + i for i, k in enumerate([250, 400, 600, 850, 1200, 1700, 2300, 3000, 3800, 4700, 5800, 7000])},
        }]
        self._write_chunks(chunks)
        loader = ChunkProfileLoader(self.jsonl_path)
        chunk = loader.get_chunk("vid_a", 0)
        self.assertIsInstance(chunk, ChunkProfile)
        self.assertEqual(chunk.video_id, "vid_a")
        self.assertAlmostEqual(chunk.features_v4[0], 0.1)

    def test_wrong_features_v4_dim(self):
        chunks = [{
            "video_id": "bad_video", "chunk_id": 0,
            "start_time": 0.0, "end_time": 2.0,
            "raw_features_v4": [10.0],
            "features_v4": [0.5],
            "vmaf_by_bitrate": {str(k): 80.0 for k in [250, 400, 600, 850, 1200, 1700, 2300, 3800, 4700, 5800, 7000]},
        }]
        self._write_chunks(chunks)
        with self.assertRaises(ValueError) as ctx:
            ChunkProfileLoader(self.jsonl_path)
        self.assertIn("features_v4 dim=1", str(ctx.exception))

    def test_missing_vmaf_key(self):
        chunks = [{
            "video_id": "incomplete_video", "chunk_id": 0,
            "start_time": 0.0, "end_time": 2.0,
            "raw_features_v4": [10.0, 5.0, 8.0, 3.0],
            "features_v4": [0.5, 0.5, 0.5, 0.5],
            "vmaf_by_bitrate": {"250": 80.0, "400": 82.0},
        }]
        self._write_chunks(chunks)
        with self.assertRaises(ValueError) as ctx:
            ChunkProfileLoader(self.jsonl_path)
        self.assertIn("vmaf_by_bitrate mismatch", str(ctx.exception))


# ---------------------------------------------------------------------------
# Sequential done logic tests
# ---------------------------------------------------------------------------

class TestSequentialDoneLogic(unittest.TestCase):
    """Test that sequential mode steps through chunks correctly with proper done values."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.jsonl_path = os.path.join(self.temp_dir, "chunk_profiles.jsonl")
        make_chunk_profile_jsonl(self.jsonl_path, "seq_test_video", num_chunks=30)

        self.traces = SyntheticTraceGenerator(seed=42).generate_batch(num_traces=8)

    def _make_action_z(self, top5_indices=None):
        """Make a Z vector (12-dim) with specific top-5 indices."""
        Z = np.zeros(12, dtype=np.float32)
        if top5_indices is None:
            top5_indices = [0, 1, 2, 3, 4]
        for idx in top5_indices:
            Z[idx] = 10.0 - idx
        return Z

    # ---- Test 1: reset后chunk_idx == 0 ----
    def test_reset_chunk_idx_is_zero(self):
        env = LadderSelectionEnv(
            traces=self.traces, video_profiles=[],
            mode="sequential",
            chunk_profile_path=self.jsonl_path,
            train_video_ids=["seq_test_video"],
            use_real_chunk_vmaf=True, seed=42,
        )
        env.reset()
        self.assertEqual(env.chunk_idx, 0)
        self.assertIsNotNone(env.current_chunk)
        self.assertEqual(env.current_chunk.chunk_id, 0)

    # ---- Test 2 & 3 & 4: 第一次step使用chunk_0, done=False, step后chunk_idx==1 ----
    def test_first_step_uses_chunk0_done_false_chunk_idx_becomes_1(self):
        env = LadderSelectionEnv(
            traces=self.traces, video_profiles=[],
            mode="sequential",
            chunk_profile_path=self.jsonl_path,
            train_video_ids=["seq_test_video"],
            use_real_chunk_vmaf=True, seed=42,
        )
        env.reset()
        self.assertEqual(env.chunk_idx, 0)

        obs, reward, done, info = env.step(self._make_action_z())

        self.assertFalse(done)
        self.assertEqual(env.chunk_idx, 1)
        self.assertEqual(info["chunk_idx_used"], 0)
        self.assertEqual(info["next_chunk_idx"], 1)
        self.assertFalse(info["done"])

    # ---- Test 5: 第一次step返回的next observation中V(4)等于chunk_1的features_v4 ----
    def test_first_step_next_observation_v4_is_chunk1_features(self):
        env = LadderSelectionEnv(
            traces=self.traces, video_profiles=[],
            mode="sequential",
            chunk_profile_path=self.jsonl_path,
            train_video_ids=["seq_test_video"],
            use_real_chunk_vmaf=True, seed=42,
        )
        env.reset()

        expected_v4 = env.current_chunks[1].features_v4

        obs, reward, done, info = env.step(self._make_action_z())

        actual_v4 = obs["observation"][-4:]
        np.testing.assert_array_almost_equal(actual_v4, expected_v4)

    # ---- Test 6 & 7 & 8: 连续step完整episode，step数=30，前29次done=False，第30次done=True ----
    def test_full_episode_30_steps_done_pattern(self):
        env = LadderSelectionEnv(
            traces=self.traces, video_profiles=[],
            mode="sequential",
            chunk_profile_path=self.jsonl_path,
            train_video_ids=["seq_test_video"],
            use_real_chunk_vmaf=True, seed=42,
        )
        env.reset()

        done_count = 0
        for step in range(30):
            obs, reward, done, info = env.step(self._make_action_z())
            if step < 29:
                self.assertFalse(done, f"step {step} should not be done")
            else:
                self.assertTrue(done, f"step 29 (last) should be done")
            if done:
                done_count += 1

        self.assertEqual(done_count, 1, "exactly one done=True in 30 steps")

    # ---- Test 9: episode结束时不会越界访问chunk_30 ----
    def test_no_out_of_bounds_on_last_step(self):
        env = LadderSelectionEnv(
            traces=self.traces, video_profiles=[],
            mode="sequential",
            chunk_profile_path=self.jsonl_path,
            train_video_ids=["seq_test_video"],
            use_real_chunk_vmaf=True, seed=42,
        )
        env.reset()

        for step in range(30):
            obs, reward, done, info = env.step(self._make_action_z())

        self.assertEqual(env.chunk_idx, 29)  # stayed at last used chunk_idx
        self.assertIsNone(env.current_chunk)
        self.assertEqual(env.current_video.num_chunks, 30)

    # ---- Test 10: synthetic one_shot模式仍然step后done=True ----
    def test_one_shot_step_returns_done_true(self):
        from src.features.video_extractor import SyntheticVideoProfileGenerator
        videos = list(SyntheticVideoProfileGenerator(seed=42).generate_batch(num_videos=2))
        env = LadderSelectionEnv(
            traces=self.traces, video_profiles=videos,
            mode="one_shot", seed=42,
        )
        env.reset()
        obs, reward, done, info = env.step(self._make_action_z())
        self.assertTrue(done)

    # ---- Extra: info contains all required fields ----
    def test_sequential_info_contains_required_fields(self):
        env = LadderSelectionEnv(
            traces=self.traces, video_profiles=[],
            mode="sequential",
            chunk_profile_path=self.jsonl_path,
            train_video_ids=["seq_test_video"],
            use_real_chunk_vmaf=True, seed=42,
        )
        env.reset()

        obs, reward, done, info = env.step(self._make_action_z())

        for field in ["video_id", "chunk_idx_used", "next_chunk_idx",
                      "start_time", "end_time", "done", "ladder",
                      "reward", "aggregate_metrics"]:
            self.assertIn(field, info, f"info missing field: {field}")

        self.assertEqual(info["video_id"], "seq_test_video")
        self.assertEqual(info["chunk_idx_used"], 0)
        self.assertEqual(info["next_chunk_idx"], 1)  # next chunk after step 0
        self.assertEqual(info["start_time"], 0.0)
        self.assertEqual(info["end_time"], 2.0)
        self.assertFalse(info["done"])

    # ---- Extra: last step info fields ----
    def test_last_step_info_fields(self):
        env = LadderSelectionEnv(
            traces=self.traces, video_profiles=[],
            mode="sequential",
            chunk_profile_path=self.jsonl_path,
            train_video_ids=["seq_test_video"],
            use_real_chunk_vmaf=True, seed=42,
        )
        env.reset()

        for _ in range(30):
            obs, reward, done, info = env.step(self._make_action_z())

        self.assertEqual(info["video_id"], "seq_test_video")
        self.assertEqual(info["chunk_idx_used"], 29)
        self.assertIsNone(info["next_chunk_idx"])
        self.assertEqual(info["start_time"], 58.0)
        self.assertEqual(info["end_time"], 60.0)
        self.assertTrue(info["done"])

    # ---- Extra: ladder bitrates in info ----
    def test_info_ladder_bitrates(self):
        env = LadderSelectionEnv(
            traces=self.traces, video_profiles=[],
            mode="sequential",
            chunk_profile_path=self.jsonl_path,
            train_video_ids=["seq_test_video"],
            use_real_chunk_vmaf=True, seed=42,
        )
        env.reset()

        Z = self._make_action_z([0, 1, 2, 3, 4])
        obs, reward, done, info = env.step(Z)

        self.assertEqual(len(info["ladder"]), 5)
        self.assertIsInstance(info["ladder"], list)


# ---------------------------------------------------------------------------
# Sequential init / validation tests
# ---------------------------------------------------------------------------

class TestSequentialEnvInit(unittest.TestCase):
    """Test sequential mode initialization and validation."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.jsonl_path = os.path.join(self.temp_dir, "chunk_profiles.jsonl")
        make_chunk_profile_jsonl(self.jsonl_path, "seq_test_video", num_chunks=5)
        self.traces = SyntheticTraceGenerator(seed=42).generate_batch(num_traces=8)

    def test_sequential_init_and_video_id_validation(self):
        env = LadderSelectionEnv(
            traces=self.traces, video_profiles=[],
            mode="sequential",
            chunk_profile_path=self.jsonl_path,
            train_video_ids=["seq_test_video"],
            use_real_chunk_vmaf=True, seed=42,
        )
        self.assertEqual(env.mode, "sequential")
        self.assertEqual(env._train_video_ids, ["seq_test_video"])

    def test_sequential_missing_video_id_raises(self):
        with self.assertRaises(ValueError) as ctx:
            LadderSelectionEnv(
                traces=self.traces, video_profiles=[],
                mode="sequential",
                chunk_profile_path=self.jsonl_path,
                train_video_ids=["nonexistent_video"],
                use_real_chunk_vmaf=True, seed=42,
            )
        self.assertIn("not found in", str(ctx.exception))

    def test_sequential_missing_path_raises(self):
        with self.assertRaises(FileNotFoundError):
            LadderSelectionEnv(
                traces=self.traces, video_profiles=[],
                mode="sequential",
                chunk_profile_path="/nonexistent/path.jsonl",
                train_video_ids=["seq_test_video"],
                use_real_chunk_vmaf=True, seed=42,
            )

    def test_invalid_mode_raises(self):
        with self.assertRaises(ValueError) as ctx:
            LadderSelectionEnv(
                traces=self.traces, video_profiles=[],
                mode="invalid_mode", seed=42,
            )
        self.assertIn("'one_shot' or 'sequential'", str(ctx.exception))


# ---------------------------------------------------------------------------
# Simulator vmaf_override test
# ---------------------------------------------------------------------------

class TestVmafOverrideInSimulator(unittest.TestCase):
    """Test vmaf_override parameter in ChunkLevelSimulator."""

    def test_simulator_accepts_vmaf_override(self):
        sim = ChunkLevelSimulator(chunk_duration=2.0, buffer_size=60.0, rtt_ms=80.0)
        traces = SyntheticTraceGenerator(seed=42).generate_batch(num_traces=2)
        trace = traces[0]

        from src.features.video_extractor import VideoProfile
        dummy_video = VideoProfile(
            video_id="dummy",
            feature=np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float32),
            chunk_sizes={k: np.ones(30, dtype=np.float32) * 100.0 for k in [250, 400, 600, 850, 1200, 1700, 2300, 3000, 3800, 4700, 5800, 7000]},
            vmaf={k: np.ones(30, dtype=np.float32) * 80.0 for k in [250, 400, 600, 850, 1200, 1700, 2300, 3000, 3800, 4700, 5800, 7000]},
            num_chunks=30, chunk_duration=2.0,
        )
        ladder = [250, 850, 1700, 3000, 5800]
        vmaf_override = {str(k): 90.0 for k in ladder}

        metrics = sim.simulate_session(
            bitrate_ladder=ladder,
            video_profile=dummy_video,
            network_trace=trace,
            abr_algorithm="mpc",
            vmaf_override=vmaf_override,
        )
        self.assertAlmostEqual(metrics.avg_quality, 0.9, places=5)


# ---------------------------------------------------------------------------
# Synthetic compatibility tests
# ---------------------------------------------------------------------------

class TestSyntheticCompatibility(unittest.TestCase):
    """Test that synthetic mode is unaffected by sequential changes."""

    def setUp(self):
        self.traces = SyntheticTraceGenerator(seed=42).generate_batch(num_traces=8)
        from src.features.video_extractor import SyntheticVideoProfileGenerator
        self.video_profiles = list(SyntheticVideoProfileGenerator(seed=42).generate_batch(num_videos=3))

    def _make_action_z(self, top5_indices=None):
        Z = np.zeros(12, dtype=np.float32)
        if top5_indices is None:
            top5_indices = [0, 1, 2, 3, 4]
        for idx in top5_indices:
            Z[idx] = 10.0 - idx
        return Z

    def test_one_shot_mode_still_works(self):
        env = LadderSelectionEnv(
            traces=self.traces, video_profiles=self.video_profiles,
            mode="one_shot", seed=42,
        )
        obs = env.reset()
        self.assertEqual(obs["observation"].shape[0], 32)
        self.assertEqual(env.mode, "one_shot")
        obs2, reward, done, info = env.step(self._make_action_z())
        self.assertTrue(done)
        self.assertIn("ladder", info)
        self.assertEqual(len(info["ladder"]), 5)

    def test_one_shot_evaluate_ladder(self):
        env = LadderSelectionEnv(
            traces=self.traces, video_profiles=self.video_profiles,
            mode="one_shot", seed=42,
        )
        env.reset()
        ladder = [250, 850, 1700, 3000, 5800]
        eval_result = env.evaluate_ladder(ladder)
        self.assertIsNotNone(eval_result.metrics)
        self.assertIsNotNone(eval_result.reward)


# ---------------------------------------------------------------------------
# collect_rollouts tests
# ---------------------------------------------------------------------------

class TestCollectRollouts(unittest.TestCase):
    """Test collect_rollouts handles multi-step episodes correctly."""

    def setUp(self):
        self.traces = SyntheticTraceGenerator(seed=42).generate_batch(num_traces=16)

    def _make_action_z(self, top5_indices=None):
        Z = np.zeros(12, dtype=np.float32)
        if top5_indices is None:
            top5_indices = [0, 1, 2, 3, 4]
        for idx in top5_indices:
            Z[idx] = 10.0 - idx
        return Z

    # ---- Test 1: synthetic one_shot mode per episode 1 step ----
    def test_one_shot_collect_rollouts_one_step_per_episode(self):
        from src.features.video_extractor import SyntheticVideoProfileGenerator
        from src.training.ppo_trainer import PPOTrainer
        from src.models.actor_critic import ActorCriticNetwork

        videos = list(SyntheticVideoProfileGenerator(seed=42).generate_batch(num_videos=3))
        env = LadderSelectionEnv(
            traces=self.traces, video_profiles=videos,
            mode="one_shot", seed=42,
        )
        model = ActorCriticNetwork(state_dim=32, action_dim=12, hidden_dims=[64, 32])
        trainer = PPOTrainer(env=env, model=model, update_epochs=1, minibatch_size=8)

        batch = trainer.collect_rollouts(num_episodes=4)

        # one_shot: 4 episodes x 1 step = 4 step-level observations
        self.assertEqual(len(batch.observations), 4)
        self.assertEqual(len(batch.episode_rewards), 4)
        self.assertEqual(batch.episode_lengths, [1, 1, 1, 1])
        # single-step episode: episode total == the only step's raw reward (within fp precision)
        self.assertAlmostEqual(batch.episode_rewards[0], float(batch.returns[0]), places=4)

    # ---- Test 2: real_chunk sequential mode per episode 30 steps ----
    def test_sequential_collect_rollouts_30_steps_per_episode(self):
        from src.training.ppo_trainer import PPOTrainer
        from src.models.actor_critic import ActorCriticNetwork

        # Use a temp jsonl with 30 chunks
        temp_dir = tempfile.mkdtemp()
        jsonl_path = os.path.join(temp_dir, "chunk_profiles.jsonl")
        make_chunk_profile_jsonl(jsonl_path, "seq30_video", num_chunks=30)

        env = LadderSelectionEnv(
            traces=self.traces, video_profiles=[],
            mode="sequential",
            chunk_profile_path=jsonl_path,
            train_video_ids=["seq30_video"],
            use_real_chunk_vmaf=True, seed=42,
        )
        model = ActorCriticNetwork(state_dim=32, action_dim=12, hidden_dims=[64, 32])
        trainer = PPOTrainer(env=env, model=model, update_epochs=1, minibatch_size=16)

        batch = trainer.collect_rollouts(num_episodes=2)

        # 2 episodes x 30 steps = 60 step-level observations
        self.assertEqual(len(batch.observations), 60)
        self.assertEqual(len(batch.episode_rewards), 2)
        # episode_lengths should be [30, 30]
        self.assertEqual(batch.episode_lengths, [30, 30])

    # ---- Test 3: episodes_per_update=2 gives 60 rewards ----
    def test_episodes_per_update_2_gives_60_rewards(self):
        from src.training.ppo_trainer import PPOTrainer
        from src.models.actor_critic import ActorCriticNetwork

        temp_dir = tempfile.mkdtemp()
        jsonl_path = os.path.join(temp_dir, "chunk_profiles.jsonl")
        make_chunk_profile_jsonl(jsonl_path, "seq30_video", num_chunks=30)

        env = LadderSelectionEnv(
            traces=self.traces, video_profiles=[],
            mode="sequential",
            chunk_profile_path=jsonl_path,
            train_video_ids=["seq30_video"],
            use_real_chunk_vmaf=True, seed=42,
        )
        model = ActorCriticNetwork(state_dim=32, action_dim=12, hidden_dims=[64, 32])
        trainer = PPOTrainer(env=env, model=model, update_epochs=1, minibatch_size=16)

        batch = trainer.collect_rollouts(num_episodes=2)
        self.assertEqual(len(batch.observations), 60)

    # ---- Test 4: step count is 60 for 2 episodes of 30 steps each ----
    def test_sequential_2episodes_60steps_observations(self):
        from src.training.ppo_trainer import PPOTrainer
        from src.models.actor_critic import ActorCriticNetwork

        temp_dir = tempfile.mkdtemp()
        jsonl_path = os.path.join(temp_dir, "chunk_profiles.jsonl")
        make_chunk_profile_jsonl(jsonl_path, "seq30_video", num_chunks=30)

        env = LadderSelectionEnv(
            traces=self.traces, video_profiles=[],
            mode="sequential",
            chunk_profile_path=jsonl_path,
            train_video_ids=["seq30_video"],
            use_real_chunk_vmaf=True, seed=42,
        )
        model = ActorCriticNetwork(state_dim=32, action_dim=12, hidden_dims=[64, 32])
        trainer = PPOTrainer(env=env, model=model, update_epochs=1, minibatch_size=16)

        batch = trainer.collect_rollouts(num_episodes=2)

        # 2 episodes of 30 steps = 60 observations
        self.assertEqual(len(batch.observations), 60)
        self.assertEqual(batch.episode_lengths, [30, 30])

    # ---- Test 5: _compute_returns_advantages unchanged ----
    def test_compute_returns_advantages_unchanged(self):
        from src.training.ppo_trainer import PPOTrainer
        from src.models.actor_critic import ActorCriticNetwork
        import inspect

        from src.features.video_extractor import SyntheticVideoProfileGenerator
        videos = list(SyntheticVideoProfileGenerator(seed=42).generate_batch(num_videos=2))
        env = LadderSelectionEnv(
            traces=self.traces, video_profiles=videos,
            mode="one_shot", seed=42,
        )
        model = ActorCriticNetwork(state_dim=32, action_dim=12, hidden_dims=[64, 32])
        trainer = PPOTrainer(env=env, model=model, update_epochs=1, minibatch_size=4)

        # Check method source hasn't changed
        src = inspect.getsource(trainer._compute_returns_advantages)
        # Should contain the standard GAE formula
        self.assertIn("gamma", src)
        self.assertIn("gae_lambda", src)
        self.assertIn("non_terminal", src)
        # Should not have any extra clipping or novel reward transforms
        self.assertNotIn("clip", src.lower())

    # ---- Test 6: PPO update unchanged (policy loss formula) ----
    def test_ppo_policy_loss_formula_unchanged(self):
        from src.training.ppo_trainer import PPOTrainer
        import inspect
        from src.models.actor_critic import ActorCriticNetwork

        from src.features.video_extractor import SyntheticVideoProfileGenerator
        videos = list(SyntheticVideoProfileGenerator(seed=42).generate_batch(num_videos=2))
        env = LadderSelectionEnv(
            traces=self.traces, video_profiles=videos,
            mode="one_shot", seed=42,
        )
        model = ActorCriticNetwork(state_dim=32, action_dim=12, hidden_dims=[64, 32])
        trainer = PPOTrainer(env=env, model=model, update_epochs=1, minibatch_size=4)

        src = inspect.getsource(trainer.update)
        # Standard PPO policy loss should have ratio and clip
        self.assertIn("ratio", src)
        self.assertIn("clip", src)
        self.assertIn("advantage", src)
        self.assertIn("policy_loss", src)


if __name__ == "__main__":
    unittest.main(verbosity=2)