"""
PyTorch actor-critic model for ladder selection.
"""

from __future__ import annotations

# 
# 这个文件定义 PPO 使用的 Actor-Critic 网络。
# 网络接收环境状态和动作掩码，输出策略分布与状态价值。

from typing import List, Sequence, Tuple

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical


class ActorCriticNetwork(nn.Module):
    """用于 ladder 选择任务的策略网络和值函数网络。"""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dims: Sequence[int] = (128, 128),
        device: str | torch.device = "cpu",
    ):
        """初始化共享骨干网络、策略头和值函数头。"""
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.device = torch.device(device)

        layers = []
        input_dim = state_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.Tanh())
            input_dim = hidden_dim
        self.backbone = nn.Sequential(*layers)
        self.policy_head = nn.Linear(input_dim, action_dim)
        self.value_head = nn.Linear(input_dim, 1)
        self.to(self.device)

    def forward(self, observations: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """前向传播，输出策略 logits 和状态价值。"""
        features = self.backbone(observations)
        logits = self.policy_head(features)
        values = self.value_head(features).squeeze(-1)
        return logits, values

    def act(
        self,
        observation: np.ndarray | torch.Tensor,
        action_mask: np.ndarray | torch.Tensor,
        candidate_bitrates: Sequence[int],
        ladder_size: int,
        min_spacing_kbps: int,
        deterministic: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, float, float]:
        """
        根据当前状态输出 12 维得分向量 Z，以及 Top-K(Z) 对应的 ladder indices。

        Returns
        -------
        Z : np.ndarray (12,)        — 未归一化得分向量
        ladder_indices : np.ndarray (K,) — Top-K indices（升序排列）
        log_prob : float             — Top-K 的联合对数概率
        value : float                — 状态价值
        """
        obs_tensor = self._to_tensor(observation).unsqueeze(0)
        logits, value = self.forward(obs_tensor)          # logits: [1, 12]

        Z = logits[0].cpu().detach().numpy()             # [12,] raw scores

        # Top-K 选择（升序）
        topk_indices = np.argsort(Z)[-ladder_size:][::-1]
        topk_indices = np.sort(topk_indices)

        # 在 Z（作为 Categorical logits）上计算 Top-K 的联合 log-prob
        Z_tensor = logits[0]
        dist = Categorical(logits=Z_tensor)
        log_prob = sum(dist.log_prob(torch.tensor(idx, device=self.device, dtype=torch.int64))
                       for idx in topk_indices)

        return (Z.astype(np.float32),
                topk_indices.astype(np.int64),
                float(log_prob.item()),
                float(value.item()))

    def evaluate_actions(
        self,
        observations: torch.Tensor,
        action_masks: torch.Tensor,
        actions: torch.Tensor,
        candidate_bitrates: Sequence[int],
        ladder_size: int,
        min_spacing_kbps: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        批量计算 Top-K 动作的联合对数概率、熵和值函数。

        actions: [batch, ladder_size] Top-K indices（来自 model.act() 返回的 Z 的 Top-5）
        """
        logits, values = self.forward(observations)          # [batch, 12]
        batch_log_probs: List[torch.Tensor] = []
        batch_entropies: List[torch.Tensor] = []

        for batch_idx in range(observations.shape[0]):
            Z = logits[batch_idx]
            dist = Categorical(logits=Z)
            # 对 Top-K indices 求和 log-prob
            indices = actions[batch_idx].to(device=self.device, dtype=torch.int64)
            log_prob = sum(dist.log_prob(indices[j]) for j in range(indices.shape[0]))
            # 熵：用 Categorical(Z) 的熵 × ladder_size（近似）
            entropy = dist.entropy().mean()
            batch_log_probs.append(log_prob)
            batch_entropies.append(entropy)

        return torch.stack(batch_log_probs), torch.stack(batch_entropies), values

    def save(self, filepath: str) -> None:
        """保存模型参数。"""
        torch.save(self.state_dict(), filepath)

    def load(self, filepath: str, map_location: str | torch.device = "cpu") -> None:
        """加载模型参数。"""
        state_dict = torch.load(filepath, map_location=map_location)
        self.load_state_dict(state_dict)
        self.to(self.device)

    def _to_tensor(self, value: np.ndarray | torch.Tensor) -> torch.Tensor:
        """把输入统一转换成当前设备上的 float32 张量。"""
        if isinstance(value, torch.Tensor):
            return value.to(device=self.device, dtype=torch.float32)
        return torch.as_tensor(value, dtype=torch.float32, device=self.device)

    def _sample_ladder_actions(
        self,
        logits: torch.Tensor,
        base_mask: torch.Tensor,
        candidate_bitrates: Sequence[int],
        ladder_size: int,
        min_spacing_kbps: int,
        deterministic: bool,
        provided_actions: torch.Tensor | None = None,
    ) -> Tuple[List[int], torch.Tensor, torch.Tensor]:
        """使用同一组 logits 逐步选出整套 ladder，并累加联合 log-prob。"""
        selected_indices: List[int] = []
        total_log_prob = torch.zeros((), dtype=torch.float32, device=logits.device)
        total_entropy = torch.zeros((), dtype=torch.float32, device=logits.device)

        for step_idx in range(ladder_size):
            try:
                step_mask = self._build_selection_mask(
                    base_mask=base_mask,
                    candidate_bitrates=candidate_bitrates,
                    selected_indices=selected_indices,
                    ladder_size=ladder_size,
                    min_spacing_kbps=min_spacing_kbps,
                )
            except RuntimeError:
                # 防御性：约束冲突导致无有效动作时，
                # 从未选中的候选中强制选 logits 最高的，忽略间距约束。
                already_selected = set(selected_indices)
                remaining = [i for i in range(len(candidate_bitrates)) if i not in already_selected]
                if not remaining:
                    raise RuntimeError("No actions remaining to select")
                fallback_logits = logits.clone()
                fallback_logits[list(already_selected)] = -1e9
                action = torch.argmax(fallback_logits)
                total_log_prob = total_log_prob + Categorical(logits=logits).log_prob(action)
                total_entropy = total_entropy + Categorical(logits=logits).entropy()
                selected_indices.append(int(action.item()))
                continue

            masked_logits = logits.masked_fill(step_mask <= 0, -1e9)
            dist = Categorical(logits=masked_logits)
            if provided_actions is not None:
                action = provided_actions[step_idx].to(dtype=torch.int64, device=logits.device)
            else:
                action = torch.argmax(dist.probs, dim=-1) if deterministic else dist.sample()
            # 防御性：当采样/贪心选到了导致后续无有效动作的索引时，
            # 强制从剩余未选中且未违约束的候选中选 logits 最高的。
            if step_mask[action].item() <= 0:
                remaining_mask = step_mask.clone()
                remaining_mask[action] = 0.0
                fallback_logits = logits.masked_fill(remaining_mask <= 0, -1e9)
                action = torch.argmax(fallback_logits)
            total_log_prob = total_log_prob + dist.log_prob(action)
            total_entropy = total_entropy + dist.entropy()
            selected_indices.append(int(action.item()))

        return selected_indices, total_log_prob, total_entropy

    @staticmethod
    def _build_selection_mask(
        base_mask: torch.Tensor,
        candidate_bitrates: Sequence[int],
        selected_indices: Sequence[int],
        ladder_size: int,
        min_spacing_kbps: int,
    ) -> torch.Tensor:
        """基于固定 logits 构造每一步选码率时的约束掩码。"""
        candidate_array = np.asarray(candidate_bitrates, dtype=np.int32)
        selected_bitrates = [int(candidate_array[int(index)]) for index in selected_indices]
        remaining_after_pick = ladder_size - len(selected_indices) - 1
        lower_bound = -float("inf") if not selected_bitrates else selected_bitrates[-1] + min_spacing_kbps
        max_candidate = int(candidate_array[-1]) - remaining_after_pick * min_spacing_kbps
        mask = base_mask.clone()

        for idx, bitrate in enumerate(candidate_array):
            if idx in selected_indices:
                mask[idx] = 0.0
            elif int(bitrate) < lower_bound:
                mask[idx] = 0.0
            elif remaining_after_pick > 0 and int(bitrate) > max_candidate:
                mask[idx] = 0.0

        if torch.sum(mask > 0).item() <= 0:
            raise RuntimeError("No valid actions remain for ladder selection")
        return mask


__all__ = ["ActorCriticNetwork"]
