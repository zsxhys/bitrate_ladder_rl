# 项目改进对比分析

---

## 1. 总体改进概览

- **State 设计**：F(8) 从单客户端统计升级为多客户端带宽分布统计，直接感知客户端异构性；H(12) 从"上一次 ladder"扩展为滑动窗口频率分布；总维度从 19 维扩充至 32 维
- **动作机制**：从 autoregressive 41-dim 离散选择改为 12-dim Z 向量 + Top-K 生成，消除约束冲突、稀疏性问题
- **Reward 函数**：从多项组合（含 storage_cost / coverage_bonus）简化为论文标准形式 `mean(QoE) - λ×std(QoE)`
- **视频质量建模**：从基于 SI/TI 特征的动态模拟 VMAF 改为固定 lookup table，提高可复现性
- **系统架构**：从原型拼接演变为完整的 YAML 配置化 RL pipeline，支持 synthetic 和 DeepLadder 真实轨迹双数据源

---

## 2. 核心改进点对比

### 2.1 状态设计（State）

| 修改前 | 修改后 |
|--------|--------|
| 19 维，结构 `[B(6)\|prev_ladder(5)\|V(8)]` | 32 维，结构 `[B(8)\|H(12)\|F(8)\|V(4)]` |
| B(6)：6-bucket 对数分箱 | B(8)：8-bucket 扩展分箱（含 0.0 和 +inf 边界处理） |
| H：无独立历史跟踪器，仅 prev_ladder_normalized(5) | H(12)：BitrateHistoryTracker 滑动窗口频率分布（100 步记忆） |
| F(8)：`compute_historical_stats(current_traces[0])`，仅第一条 trace | F(8)：`compute_multi_client_stats(history_traces)`，历史观测窗口内所有 client traces 拼接统计 |
| F(8) 语义：`[mean, std, min, max, p25, p50, p75, trend]` | F(8) 语义：`[min, p10, p25, p50, p75, p90, max, std]` |
| V(8)：`(motion, texture, complexity, brightness_variance)` 语义模糊 | V(4)：`(SI_mean, SI_std, TI_mean, TI_std)` 符合 VQEG 标准 |

**改进效果**：
- 历史观测窗口的多客户端拼接统计使 F(8) 直接反映"最差客户端带宽"（min）、"带宽多样性"（std）等关键信息，为 reward 差异化提供信息基础
- H(12) 赋予策略历史记忆能力，可感知自身行为模式而非仅依赖当前 state
- V(4) 语义标准化，便于与 VMAF lookup table 建立可解释映射

---

### 2.2 动作设计（Action）

| 修改前 | 修改后 |
|--------|--------|
| autoregressive 逐步选择 5 个码率 index | Z → Top-K 机制：12-dim 连续向量 Z，排序取 Top-5 |
| 候选码率数：41 个（过密） | 候选码率数：12 个（论文标准码率，250~7000 Kbps） |
| log_prob：逐位 Categorical 乘积（41-dim 高维稀疏） | log_prob：12-dim Categorical Top-5 求和 |
| `_build_selection_mask` 逐位掩码 | Top-5 天然满足升序；防御性 fallback 处理冲突 |
| 骨架默认 `[128, 128]`（硬编码） | `hidden_dims` 从 `configs/default.yaml` 读取 `[256, 128]` |

**改进效果**：
- Z 向量将动作空间从显式组合（41 选 5）降为连续 12 维，策略梯度信号更稠密
- 消除 autoregressive 41-dim 在约束下的 RuntimeError（高索引选完后续无可选）
- 12-dim Z 避免了高维稀疏导致的策略退化问题

---

### 2.3 奖励函数（Reward）

| 修改前 | 修改后 |
|--------|--------|
| `mean(QoE) - 0.1×std(QoE) - 0.05×storage_cost + coverage_bonus` | `mean(QoE) - λ×std(QoE)`，λ=0.1 |
| storage_cost： ladder 存储成本（线性惩罚） | 移除 |
| coverage_bonus：ladder 覆盖范围奖励（额外加分） | 移除 |
| alpha / beta / lambda_f 硬编码 | 通过 `reward_config` 字典注入，支持 YAML 配置 |
| reward 配置位置：`streaming_env.py` 内部默认值 | reward 配置位置：`configs/default.yaml` → `main.py` → env |

**改进效果**：
- 移除 storage_cost 和 coverage_bonus 使 reward 物理意义更纯粹，策略优化目标单一清晰
- 与论文标准 reward 形式完全对齐，便于对比和复现
- 配置化后超参调整无需修改代码，通过 YAML 或 CLI 即可注入

---

### 2.4 视频质量建模（VMAF）

| 修改前 | 修改后 |
|--------|--------|
| 动态模拟：`base_quality + detail_bonus - quality_penalty + chunk_quality_variation` | 固定 lookup table：`VMAF_TABLE[bitrate]` |
| chunk 间有随机波动（periodic + noise） | 所有 chunk 同一 bitrate 对应固定 VMAF 值 |
| 单调化：`np.maximum.accumulate(vmaf_matrix, axis=0)` + clip | 固定 table 天然满足单调性 |
| 无 lookup 表，每条视频 VMAF 均不同 | 12 个固定码率对应 12 个固定分值（30~93） |
| VMAF 范围：`[5, 99]`（clip 后） | VMAF 范围：`[30, 93]`（对应真实 VMAF 分布） |
| `generate_profile()` 中逐码率计算 | `_vmaf_from_table(bitrate)` 查表 + 最近邻 fallback |
| npz 加载：直接使用旧 VMAF 值 | npz 加载：`_vmaf_from_table()` 重映射，保证一致性 |

**改进效果**：
- 消除视频内容模拟噪声，同一 bitrate 在任何视频下对应相同 VMAF，实验可严格复现
- VMAF table 基于实际 VMAF 分布（250Kbps≈30, 7000Kbps≈93），与真实编码质量对齐
- 最近邻 fallback 使加载旧 npz 文件时自动兼容新 table，无需重新生成数据

**代码位置**：`src/features/video_extractor.py:8` `VMAF_TABLE`，`src/features/video_extractor.py:22` `_vmaf_from_table()`，`src/features/video_extractor.py:166-168` `generate_profile()` 调用处

---

### 2.5 系统架构

| 修改前 | 修改后 |
|--------|--------|
| 19 维 state（分散且冗余） | 32 维 state（清晰分组 B/H/F/V） |
| hidden_dims 硬编码为 `[128, 128]` | `configs/default.yaml` 统一管理，训练和实验脚本共用 |
| 仅 synthetic 数据 | synthetic + DeepLadder 真实轨迹（`--trace-source deepladder`） |
| 码率候选 41 个 | 12 个标准码率（250~7000 Kbps） |
| 无专门日志格式 | 分块格式化训练日志（reward / loss / ladders 分组对齐） |
| `sample_random_ladder` 无防御性 fallback | 防御性 try/except fallback 处理约束冲突 |
| 无 YAML 配置 | YAML 配置 + CLI `--config` 注入，支持超参独立调整 |

**改进效果**：
- 完整 RL pipeline 可独立运行：数据生成 → 训练 → 评估 → 基线对比
- synthetic + real 双数据源覆盖实验全流程，无需人工接入真实轨迹
- 训练脚本和实验脚本通过同一 YAML 配置文件保证 hidden_dims 一致，消除模型加载警告

---

## 3. 改进后的系统能力

- **完整 RL 训练流程**：PPO（Gae-λ，γ=0.99）+ GAE advantage + entropy bonus + gradient clipping，可稳定收敛
- **多客户端仿真**：MPCABR 控制器驱动 chunk 级播放仿真，支持 `num_clients` 批量并发
- **双数据源支持**：synthetic 数据（快速原型验证）和 DeepLadder 真实轨迹（741 条，train 541 / test 200）零代码切换
- **灵活配置管理**：超参（alpha / beta / lambda_f / entropy_coef / hidden_dims）全部通过 YAML 注入，无需修改代码
- **Baseline 对比框架**：`evaluate_dynamic_vs_fixed.py` 支持 dynamic RL vs Pensieve-style vs equal-spaced vs random 四路对比
- **状态可解释性**：32 维 state 分组清晰（B/H/F/V），F(8) 直接反映客户端带宽多样性

---

## 4. 当前仍存在的问题

### 策略塌缩

- **现象**：训练后策略趋向固定 ladder `[250, 2300, 3000, 3800, 4700]`，entropy 虽非零但 Top-5 输出已收敛
- **根因**：`mean - λ×std` reward 天然倾向于保守解（低码率 = 低 rebuffer + 低 std）；entropy_coef=0.01 探索压力不足
- **验证**：counterfactual 测试（固定 B/H/V，仅改变 F(8)）显示 Top-5 indices 完全不变

### State 利用不足

- F(8) 的 8 个分量（min / p10 / ... / std）在骨架网络的共享 Tanh 骨架中被其他 24 维 state 稀释
- 训练后的模型对 F(8) 极端变化的 Z 输出差异 < 0.03（与随机模型相当），说明骨架尚未学会有效利用多客户端统计信息

### 可能的改进方向

1. **增大 entropy_coef**（最简方案）：`configs/default.yaml` 中 `entropy_coef: 0.01` → `0.1~0.3`，增加探索压力
2. **骨架结构改进**：在 `actor_critic.py` 中对 F(8) 单独加专用映射层（如独立 small FC），增强其对策略的影响力
3. **Reward 归一化**：不同 trace 的 QoE 量级差异较大，可考虑对 reward 或 advantages 做归一化，改善 PPO 更新稳定性
