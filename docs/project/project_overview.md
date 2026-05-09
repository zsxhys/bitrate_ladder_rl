# 项目名称
服务器端基于强化学习的自适应码率阶梯生成（Bitrate Ladder Optimization via RL）

---

## 1. 项目背景与问题定义

- **任务**：在服务器端一次性为一段视频确定完整的编码码率集合（bitrate ladder），而非逐客户端在线决策
- **目标**：所选 ladder 应在多客户端异构网络条件下最大化整体 QoE
- **核心挑战**：
  - 服务器不知道每个客户端的真实网络状态
  - 码率阶梯需要在高画质（高码率）和低卡顿（低码率）之间取得平衡
  - 多客户端 QoE 存在差异，reward 需要兼顾公平性（std 惩罚）
- **与 Pensieve 的区别**：Pensieve 是客户端在线 ABR（逐 chunk 决策），本项目是服务器端离线 ladder 生成（一次决策覆盖全部客户端）

---

## 2. 系统整体架构

```
网络轨迹（synthetic / deepladder）
    ↓
LadderSelectionEnv.reset() → 随机抽取 num_clients 条 traces + 1 个视频
    ↓
ActorCriticNetwork.act(state) → 输出 Z(12,) 向量
    ↓
Env.step(Z) → Top-K(Z) 生成 ladder → ChunkLevelSimulator 多客户端仿真 → Reward
    ↓
PPOTrainer.train() → 收集 rollouts → PPO 更新 → 记录历史
```

**单 episode 流程**：
- `reset()`：采样 client traces + 视频，构建 32-dim state
- `step(Z)`：Z → Top-5 indices → ladder → 多客户端 MPC ABR 仿真 → reward + `done=True`
- 完全单步（single-step）强化学习，无时序展开

---

## 3. 方法设计

### 3.1 状态空间（32 维）

| 分量 | 维度 | 来源 | 物理含义 |
|------|------|------|---------|
| B(8) | 8 | `LogarithmicBandwidthBinner` 对 `history_traces` 历史观测窗口样本分箱 | 历史观测窗口内所有 client 的带宽分布概率 |
| H(12) | 12 | `BitrateHistoryTracker` 滑动窗口频率向量 | 上一个 ladder 的码率使用分布 |
| F(8) | 8 | `NetworkPredictor.compute_multi_client_stats(history_traces)` | 历史观测窗口多 client 网络统计：min / p10 / p25 / p50 / p75 / p90 / max / std |
| V(4) | 4 | `VideoProfile.feature`（SI_mean / SI_std / TI_mean / TI_std） | 视频内容复杂度特征 |

Trace split：`history_traces` 用于构造 `B(8)` 和 `F(8)`，`eval_traces` 用于 simulator reward evaluation；默认 `history_window_samples=10`，`min_eval_samples=10`。

**状态构造位置**：`streaming_env.py` `_build_observation()`

### 3.2 动作空间（Z → Top-K）

- **Z 向量**：`actor_critic.py` 的 `policy_head` 输出 12 维未归一化得分向量
- **Top-K 选择**：取 Z 中得分最高的 K=5 个索引，排序后作为 ladder
- **约束**：选出的 5 个 bitrate indices 必须满足 `min_spacing_kbps=200`，由 `_build_selection_mask` 在策略内部强制实施
- **log_prob 计算**：将 Z 视为 12 类 Categorical 分布的 logits，对 Top-5 indices 分别求 `log_prob` 并求和

**动作构造位置**：`actor_critic.py:53` `act()`

### 3.3 奖励函数

**QoE 计算**（`chunk_simulator.py:207`）：
```
QoE_i = VMAF_i / 100 - α × rebuffer_time_i - β × smoothness_i
  其中 α=4.3, β=1.0
```

**Reward 计算**（`streaming_env.py:160`）：
```
R = mean(QoE_i) - λ × std(QoE_i)
  其中 λ=0.1（论文方案默认）
```

- `mean(QoE)`：多客户端平均质量
- `std(QoE)`：多客户端间 QoE 标准差，惩罚不公平性
- VMAF 来源：固定 lookup table（见第 6 节）

---

## 4. 核心模块实现

### src/environment/streaming_env.py

- `LadderSelectionEnv`：单步 episodic RL 环境
  - `reset()`：采样 `num_clients` 条 traces + 1 个视频，构建 state
  - `step(Z)`：接收 12-dim Z，Top-5 生成 ladder，调用 simulator，返回 reward
  - `evaluate_ladder()`：给定 ladder 做多客户端仿真，供 baseline 使用
  - `sample_random_ladder()`：在约束下随机采样合法 ladder
  - `build_equal_spaced_ladder()` / `build_pensieve_style_ladder()`：固定基线
- `reward_config`：alpha / beta / lambda_f 通过 YAML 配置注入

### src/models/actor_critic.py

- `ActorCriticNetwork`：共享 Tanh 骨干 + 分离 policy/value 头
  - `act(state)`：返回 `(Z, ladder_indices, log_prob, value)`
  - `evaluate_actions(batch)`：PPO 更新时重新计算 batch 的 log_prob 和 entropy
  - Top-K log_prob：`Categorical(logits=Z).log_prob(idx)` 求和
  - Entropy：`Categorical(logits=Z).entropy()` 的 batch 均值

### src/training/ppo_trainer.py

- `PPOTrainer`（别名 `A3CTrainer`）：标准 PPO 实现
  - GAE(γ=0.99, λ=0.95)，advantage 归一化
  - PPO Loss：`policy_loss + value_coef × value_loss - entropy_coef × entropy`
  - 4 update epochs，Adam lr=3e-4，grad norm clip=0.5
  - `train()`：完整训练循环，`verbose` 输出分块格式日志
  - `evaluate()`：确定性策略评估，返回 mean/std reward + mean QoE
  - `save_training_artifacts()`：输出 JSON 历史 + matplotlib PNG 曲线

### src/features/

| 模块 | 作用 |
|------|------|
| `bandwidth_binning.py` | 8-bucket 对数分箱（0.5~32 Mbps），将带宽样本转为概率分布向量 |
| `bitrate_history.py` | `BitrateHistoryTracker`：100 步滑动窗口频率分布，12 维 |
| `network_predictor.py` | `compute_multi_client_stats()`：所有 traces 拼接后统计，输出 min/p10/p25/p50/p75/p90/max/std |
| `video_extractor.py` | `SyntheticVideoProfileGenerator`：生成 chunk_sizes + VMAF 表；含固定 `VMAF_TABLE` |

### src/simulator/chunk_simulator.py

- `ChunkLevelSimulator`：基于 MPCABR 的 chunk 级播放仿真器
  - `simulate_session()`：单 client，MPC ABR 控制器，累积 rebuffer/smoothness，返回 `SessionMetrics`
  - `simulate_multi_client()`：批量运行所有 `current_traces`，聚合为 `AggregateMetrics`
  - MPCABR 评分函数：`quality_gain - 4.3×rebuffer_penalty - 0.8×smoothness_penalty`

---

## 5. 数据与实验设置

### Synthetic 数据

- `SyntheticTraceGenerator`（`src/data/network_traces.py`）：5 种网络 profile（low_stable / medium_variable / high_stable / bursty / periodic）
- `SyntheticVideoProfileGenerator`（`src/features/video_extractor.py`）：生成 chunk_sizes 和 VMAF
- 数据文件：`.npz` 格式，保存在 `data/synthetic/{traces,video_profiles}/`

### DeepLadder 真实轨迹

- 路径：`data/network_traces/{train,test}/hd_fs_*.log`
- 格式：Tab 分隔两列，时间（秒）+ 吞吐量（Mbps），每条约 24 样本 / 230 秒
- 加载器：`load_deepladder_traces()` 支持 split 自动路由
- 接入方式：`--trace-source deepladder`（零代码修改）

### 训练与评估流程

```bash
# 生成合成数据
python main.py --mode generate-data --num-traces 32 --num-videos 12

# 训练
python main.py --mode train --updates 30 --episodes-per-update 12

# 评估（synthetic）
python experiments/evaluate_dynamic_vs_fixed.py --seed 42 --num-traces 8 --num-videos 4 --episodes 4

# 评估（real trace）
python experiments/evaluate_dynamic_vs_fixed.py --trace-source deepladder --trace-split test --episodes 12
```

### 基线对比

- `fixed_pensieve_style`：近似 Pensieve 默认码率阶梯
- `fixed_equal_spaced`：等间隔码率阶梯
- `random_ladder`：约束下随机采样 ladder

---

## 6. 视频质量建模

### VMAF Lookup Table

**位置**：`src/features/video_extractor.py` 第 8-20 行

```python
VMAF_TABLE = {
    250: 30, 400: 38, 600: 45, 850: 52, 1200: 60,
    1700: 68, 2300: 75, 3000: 82, 3800: 86, 4700: 89,
    5800: 91, 7000: 93,
}
```

**使用方式**：
- `generate_profile()` 中，每个码率对应固定 VMAF 分值，所有 chunk 相同
- `VideoProfile.load()` 对已缓存的 `.npz` 做兼容性重映射，保证新旧数据一致
- `chunk_simulator.py:143` 访问 `video_profile.vmaf[bitrate][chunk_index]` 获取质量分

**相对于旧方案**：
- 旧方案：根据视频内容特征（SI/TI）动态模拟 VMAF，chunk 间有波动
- 新方案：固定 table，码率→质量映射稳定可复现，提高实验真实性

---

## 7. 当前实验结果与现象

- 系统可稳定完成训练（PPO loss 收敛，entropy 稳定）
- RL 策略生成非随机 ladder，与固定基线存在可测量 reward 差异
- DeepLadder 真实轨迹已成功接入评估流程（train 541 条 / test 200 条）
- 模型 checkpoint 可正确加载（`hidden_dims` 从 `configs/default.yaml` 读取）
- 训练日志输出格式清晰（分块 reward / loss / ladders 对比）

---

## 8. 已知问题与改进方向

### 策略塌缩

- **现象**：训练后策略趋向输出固定的保守 ladder（如 `[250, 2300, 3000, 3800, 4700]`）
- **原因分析**：
  1. 当前 reward（低码率 = 低 rebuffer + 低 std）天然倾向于保守解
  2. F(8) 多客户端统计量尚未被骨架网络有效利用（counterfactual 测试显示 Top-5 对 F(8) 变化不敏感）
  3. 12-dim Z → Top-5 的离散动作空间在 reward 单峰景观下容易锁定

### State 利用不足

- F(8) 在训练后的模型中对 Z 输出影响极小（Z diff < 0.03 对应极端 F(8) 变化）
- 骨架网络可能将 F(8) 压到了无关紧要的权重水平

### 可能的改进方向

1. **增大 entropy_coef**（方案 A）：通过增加探索压力缓解塌缩，`configs/default.yaml` 中调整
2. **改进骨架网络对 F(8) 的感知**（方案 C）：在 `actor_critic.py` 中对 F(8) 单独加浅层映射
3. **调整 reward 结构**：引入最低档位惩罚项（方案 B），引导策略不要无限制压低码率
4. **Reward 归一化**：不同 trace 的 QoE 量级差异较大，可能影响 PPO 更新稳定性
