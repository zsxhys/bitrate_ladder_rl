"""
PPO trainer for the ladder-selection environment.
"""

from __future__ import annotations

# 
# 这个文件实现 PPO 的核心训练流程，包括采样、优势估计、更新和评估。

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn
from torch.optim import Adam

from ..environment.streaming_env import LadderSelectionEnv
from ..models.actor_critic import ActorCriticNetwork


@dataclass
class RolloutBatch:
    """保存一批 rollout 数据，供 PPO 更新使用。"""

    observations: np.ndarray
    action_masks: np.ndarray
    actions: np.ndarray
    log_probs: np.ndarray
    returns: np.ndarray
    advantages: np.ndarray
    values: np.ndarray
    rewards: List[float]
    episode_rewards: List[float]
    episode_ladders: List[List[int]]
    episode_lengths: List[int]


class PPOTrainer:
    """PPO 训练器，负责和环境交互并更新策略网络。"""

    def __init__(
        self,
        env: LadderSelectionEnv,
        model: ActorCriticNetwork,
        learning_rate: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_ratio: float = 0.2,
        value_coef: float = 0.5,
        entropy_coef: float = 0.01,
        update_epochs: int = 4,
        minibatch_size: int = 32,
        max_grad_norm: float = 0.5,
        device: str = "cpu",
    ):
        """初始化 PPO 的超参数、设备和优化器。"""
        self.env = env
        self.model = model
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_ratio = clip_ratio
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.update_epochs = update_epochs
        self.minibatch_size = minibatch_size
        self.max_grad_norm = max_grad_norm
        self.device = torch.device(device)
        self.model.to(self.device)
        self.optimizer = Adam(self.model.parameters(), lr=learning_rate)

    def collect_rollouts(self, num_episodes: int, max_steps_per_episode: int = 500) -> RolloutBatch:
        """收集若干个 episode 的训练样本。

        支持 multi-step episodes（sequential real_chunk 模式）。
        每个 step 的 (s, a, log_prob, v, r, done) 都加入 batch。
        """
        observations: List[np.ndarray] = []
        action_masks: List[np.ndarray] = []
        actions: List[np.ndarray] = []
        log_probs: List[float] = []
        values: List[float] = []
        rewards: List[float] = []
        dones: List[bool] = []
        episode_rewards: List[float] = []
        episode_lengths: List[int] = []
        episode_ladders: List[List[int]] = []

        for _ in range(num_episodes):
            state = self.env.reset()
            episode_reward = 0.0
            episode_steps = 0
            steps_since_reset = 0

            while True:
                Z, action, log_prob, value = self.model.act(
                    state["observation"],
                    state["action_mask"],
                    candidate_bitrates=self.env.candidate_bitrates,
                    ladder_size=self.env.ladder_size,
                    min_spacing_kbps=self.env.min_spacing_kbps,
                    deterministic=False,
                )
                next_state, reward, done, info = self.env.step(Z)

                observations.append(state["observation"])
                action_masks.append(state["action_mask"])
                actions.append(action)
                log_probs.append(log_prob)
                values.append(value)
                rewards.append(float(reward))
                dones.append(done)

                episode_reward += reward
                episode_steps += 1
                steps_since_reset += 1

                # Guard against infinite loops (e.g. env bug returning done=False forever)
                if steps_since_reset >= max_steps_per_episode:
                    raise RuntimeError(
                        f"Episode exceeded max_steps_per_episode={max_steps_per_episode} "
                        f"without terminating. Check env step() logic."
                    )

                if done:
                    break

                state = next_state

            episode_rewards.append(episode_reward)
            episode_lengths.append(episode_steps)
            episode_ladders.append(list(info.get("ladder", [])))

        returns, advantages = self._compute_returns_advantages(rewards, values, dones)
        advantages = (advantages - advantages.mean()) / max(advantages.std(), 1e-8)
        return RolloutBatch(
            observations=np.asarray(observations, dtype=np.float32),
            action_masks=np.asarray(action_masks, dtype=np.float32),
            actions=np.asarray(actions, dtype=np.int64),
            log_probs=np.asarray(log_probs, dtype=np.float32),
            returns=returns.astype(np.float32),
            advantages=advantages.astype(np.float32),
            values=np.asarray(values, dtype=np.float32),
            rewards=rewards,
            episode_rewards=episode_rewards,
            episode_ladders=episode_ladders,
            episode_lengths=episode_lengths,
        )

    def train(
        self,
        num_updates: int = 40,
        episodes_per_update: int = 12,
        save_path: Optional[str] = None,
        verbose: bool = True,
    ) -> Dict[str, List[float]]:
        """执行完整训练循环，并记录损失和奖励历史。"""
        history: Dict[str, List[float]] = {
            "policy_loss": [],
            "value_loss": [],
            "entropy": [],
            "train_reward": [],
            "eval_reward": [],
            "train_step_reward_mean": [],
            "train_episode_total_reward_mean": [],
            "train_episode_length_mean": [],
        }
        history_ladders: List[List[List[int]]] = []
        best_eval = -float("inf")

        for update_idx in range(num_updates):
            batch = self.collect_rollouts(episodes_per_update)
            losses = self.update(batch)
            eval_summary = self.evaluate(num_episodes=max(4, episodes_per_update // 2))
            train_reward = float(np.mean(batch.episode_rewards))
            eval_reward = eval_summary["mean_reward"]
            train_step_reward_mean = float(np.mean(batch.rewards))
            train_episode_total = float(np.mean(batch.episode_rewards))
            train_episode_len = float(np.mean(batch.episode_lengths)) if batch.episode_lengths else 0.0
            history["policy_loss"].append(losses["policy_loss"])
            history["value_loss"].append(losses["value_loss"])
            history["entropy"].append(losses["entropy"])
            history["train_reward"].append(train_reward)
            history["eval_reward"].append(eval_reward)
            history["train_step_reward_mean"].append(train_step_reward_mean)
            history["train_episode_total_reward_mean"].append(train_episode_total)
            history["train_episode_length_mean"].append(train_episode_len)
            history_ladders.append([list(ladder) for ladder in batch.episode_ladders])

            saved_best = False
            if save_path and eval_summary["mean_reward"] >= best_eval:
                best_eval = eval_summary["mean_reward"]
                self.model.save(save_path)
                saved_best = True

            if verbose:
                sep = "━" * 49
                update_tag = f" Update  {update_idx + 1} / {num_updates} "
                bar = sep + "━" * (len(update_tag) - len(sep) % len(sep))
                saved_tag = " [SAVED ★]" if saved_best else ""

                # reward 行
                reward_line = (
                    f" reward  │  train  {train_reward:>8.3f}"
                    f"   eval  {eval_reward:>8.3f}"
                    f"  (std={eval_summary['std_reward']:>5.3f})"
                    f"   QoE={eval_summary['mean_qoe']:>7.3f}"
                )
                detail_line = (
                    f" detail  │  step_mean={train_step_reward_mean:>7.3f}"
                    f"  ep_total={train_episode_total:>8.3f}"
                    f"  ep_len={train_episode_len:>5.1f}"
                )

                # loss 行
                loss_line = (
                    f" loss    │  policy {losses['policy_loss']:>8.4f}"
                    f"  value  {losses['value_loss']:>8.3f}"
                    f"  entropy {losses['entropy']:>7.3f}"
                )

                # best 行
                best_line = f" best    │  {best_eval:>8.3f}" + " " * 29 + saved_tag

                # ladders 行（最多显示3个）
                ladders = batch.episode_ladders
                display_ladders = ladders[:3]
                ladder_lines = [f" ladders │  {ladder}" for ladder in display_ladders]
                if len(ladders) > 3:
                    ladder_lines.append(f"          │  ... (+{len(ladders) - 3} more)")
                elif len(ladders) == 0:
                    ladder_lines.append(f" ladders │  (none)")

                lines = [
                    sep + "━" * max(0, len(bar) - len(sep)),
                    update_tag.center(len(bar), "━"),
                    sep,
                    reward_line,
                    detail_line,
                    loss_line,
                    best_line,
                    sep,
                ] + ladder_lines + [sep]

                for line in lines:
                    print(line, flush=True)

        history["train_ladders"] = history_ladders
        return history

    def update(self, batch: RolloutBatch) -> Dict[str, float]:
        """对一批 rollout 数据执行 PPO 参数更新。"""
        obs = torch.as_tensor(batch.observations, dtype=torch.float32, device=self.device)
        masks = torch.as_tensor(batch.action_masks, dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(batch.actions, dtype=torch.int64, device=self.device)
        old_log_probs = torch.as_tensor(batch.log_probs, dtype=torch.float32, device=self.device)
        returns = torch.as_tensor(batch.returns, dtype=torch.float32, device=self.device)
        advantages = torch.as_tensor(batch.advantages, dtype=torch.float32, device=self.device)

        batch_size = obs.shape[0]
        indices = np.arange(batch_size)
        policy_losses: List[float] = []
        value_losses: List[float] = []
        entropies: List[float] = []

        for _ in range(self.update_epochs):
            np.random.shuffle(indices)
            for start in range(0, batch_size, self.minibatch_size):
                batch_index = indices[start : start + self.minibatch_size]
                log_probs, entropy, values = self.model.evaluate_actions(
                    obs[batch_index],
                    masks[batch_index],
                    actions[batch_index],
                    candidate_bitrates=self.env.candidate_bitrates,
                    ladder_size=self.env.ladder_size,
                    min_spacing_kbps=self.env.min_spacing_kbps,
                )
                ratio = torch.exp(log_probs - old_log_probs[batch_index])
                unclipped = ratio * advantages[batch_index]
                clipped = torch.clamp(ratio, 1.0 - self.clip_ratio, 1.0 + self.clip_ratio) * advantages[batch_index]
                policy_loss = -torch.min(unclipped, clipped).mean()
                value_loss = nn.functional.mse_loss(values, returns[batch_index])
                entropy_loss = entropy.mean()
                loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy_loss

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.optimizer.step()

                policy_losses.append(float(policy_loss.item()))
                value_losses.append(float(value_loss.item()))
                entropies.append(float(entropy_loss.item()))

        return {
            "policy_loss": float(np.mean(policy_losses)),
            "value_loss": float(np.mean(value_losses)),
            "entropy": float(np.mean(entropies)),
        }

    def evaluate(self, num_episodes: int = 8) -> Dict[str, float]:
        """以确定性策略评估当前模型表现。

        在 sequential / real_chunk 模式下，一个 episode = 多个 step（直到 done=True）。
        """
        rewards: List[float] = []
        qoes: List[float] = []
        episode_lengths: List[int] = []
        step_rewards: List[float] = []
        for _ in range(num_episodes):
            state = self.env.reset()
            episode_reward = 0.0
            episode_qoe_sum = 0.0
            episode_qoe_count = 0
            episode_steps = 0
            while True:
                Z, action, _, _ = self.model.act(
                    state["observation"],
                    state["action_mask"],
                    candidate_bitrates=self.env.candidate_bitrates,
                    ladder_size=self.env.ladder_size,
                    min_spacing_kbps=self.env.min_spacing_kbps,
                    deterministic=True,
                )
                state, reward, done, info = self.env.step(Z)
                episode_reward += reward
                episode_steps += 1
                step_rewards.append(float(reward))
                aggregate = info.get("aggregate_metrics")
                if aggregate is not None:
                    episode_qoe_sum += float(aggregate.mean_qoe)
                    episode_qoe_count += 1
                if done:
                    break
            rewards.append(float(episode_reward))
            episode_lengths.append(episode_steps)
            if episode_qoe_count > 0:
                qoes.append(episode_qoe_sum / episode_qoe_count)
        return {
            "mean_reward": float(np.mean(rewards)),
            "std_reward": float(np.std(rewards)),
            "mean_qoe": float(np.mean(qoes)) if qoes else float("nan"),
            "eval_episode_total_reward_mean": float(np.mean(rewards)),
            "eval_episode_length_mean": float(np.mean(episode_lengths)),
            "eval_step_reward_mean": float(np.mean(step_rewards)) if step_rewards else float("nan"),
        }

    def _compute_returns_advantages(
        self,
        rewards: Sequence[float],
        values: Sequence[float],
        dones: Sequence[bool],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """使用 GAE 计算 returns 和 advantages。"""
        rewards_arr = np.asarray(rewards, dtype=np.float32)
        values_arr = np.asarray(list(values) + [0.0], dtype=np.float32)
        dones_arr = np.asarray(dones, dtype=np.bool_)
        advantages = np.zeros_like(rewards_arr)
        gae = 0.0
        for step in reversed(range(len(rewards_arr))):
            non_terminal = 0.0 if dones_arr[step] else 1.0
            delta = rewards_arr[step] + self.gamma * values_arr[step + 1] * non_terminal - values_arr[step]
            gae = delta + self.gamma * self.gae_lambda * non_terminal * gae
            advantages[step] = gae
        returns = advantages + values_arr[:-1]
        return returns, advantages

    def save_training_artifacts(
        self,
        history: Dict[str, List[float]],
        output_dir: str | Path,
        prefix: str = "training",
    ) -> Dict[str, str]:
        """把训练历史保存为 JSON 文件和各项指标曲线图。"""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        history_path = output_path / f"{prefix}_history.json"
        history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
        saved_paths: Dict[str, str] = {"history_json": str(history_path)}

        try:
            import matplotlib.pyplot as plt
        except ImportError:
            saved_paths["plot_warning"] = "matplotlib is not installed; only history JSON was saved"
            return saved_paths

        for metric_name, values in history.items():
            if not self._is_scalar_series(values):
                continue
            figure = plt.figure(figsize=(8, 4.5))
            x_axis = np.arange(1, len(values) + 1, dtype=np.int32)
            plt.plot(x_axis, values, marker="o", linewidth=1.8)
            plt.title(metric_name.replace("_", " ").title())
            plt.xlabel("Update")
            plt.ylabel(metric_name)
            plt.grid(True, linestyle="--", alpha=0.35)
            plt.tight_layout()

            metric_path = output_path / f"{prefix}_{metric_name}.png"
            figure.savefig(metric_path, dpi=160)
            plt.close(figure)
            saved_paths[metric_name] = str(metric_path)

        overview_figure = plt.figure(figsize=(10, 6))
        x_axis = np.arange(1, len(next(iter(history.values()), [])) + 1, dtype=np.int32)
        for metric_name, values in history.items():
            if len(values) == len(x_axis) and self._is_scalar_series(values):
                plt.plot(x_axis, values, marker="o", linewidth=1.4, label=metric_name)
        plt.title("Training Metrics Overview")
        plt.xlabel("Update")
        plt.grid(True, linestyle="--", alpha=0.35)
        plt.legend()
        plt.tight_layout()

        overview_path = output_path / f"{prefix}_overview.png"
        overview_figure.savefig(overview_path, dpi=160)
        plt.close(overview_figure)
        saved_paths["overview"] = str(overview_path)
        return saved_paths

    @staticmethod
    def _is_scalar_series(values: Sequence[object]) -> bool:
        """判断一个历史序列是否适合直接画成二维折线图。"""
        if not values:
            return True
        first_item = np.asarray(values[0])
        return first_item.ndim == 0


__all__ = ["PPOTrainer", "RolloutBatch"]
