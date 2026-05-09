# 代码说明文档

## 文档定位

本文档说明当前仓库中**已经实现并可运行**的代码框架，而不是早期的完整系统蓝图。

当前项目的真实定位是：

> 一个基于模拟数据的服务器端码率阶梯强化学习研究原型

它的主要目标是先跑通下面这条研究闭环：

```text
模拟网络轨迹 + 模拟视频 profile
        ↓
服务器端 ladder 选择环境
        ↓
Actor-Critic + PPO
        ↓
Chunk 级播放仿真 + MPC ABR
        ↓
QoE / Rebuffer / Smoothness / Storage Cost
        ↓
Reward 回传给 PPO
```

---

## 当前设计原则

### 1. 先做可运行闭环

当前代码优先保证：

- 可以生成模拟数据
- 可以把数据保存为文件
- 可以从文件加载数据
- 可以训练 PPO
- 可以评估动态 ladder 与固定基线

### 2. 按 `src layout` 组织核心代码

所有真正可复用的运行时模块都放在 `src/` 下，包括：

- 数据生成
- 特征处理
- 强化学习环境
- 播放仿真
- 模型
- 训练器

### 3. 先 synthetic，后真实数据

当前阶段不接真实视频、不接真实 trace、不接 Mahimahi，不接在线服务端。
文档和代码都以 synthetic MVP 为准。

---

## 当前核心架构

```text
数据层
  ├─ SyntheticTraceGenerator
  └─ SyntheticVideoProfileGenerator

特征层
  ├─ LogarithmicBandwidthBinner
  └─ 视频内容低维特征

环境层
  └─ LadderSelectionEnv
       - 状态: B(8) + H(12) + F(8) + V(4)
       - B/F: 仅来自 history_traces 历史观测窗口
       - 动作: 12 维 logits Z，环境内部 Top-5 生成 5 档 ladder

仿真层
  └─ ChunkLevelSimulator + MPCABR

模型层
  └─ ActorCriticNetwork

训练层
  └─ PPOTrainer

实验层
  ├─ train_ladder_policy.py
  ├─ evaluate_dynamic_vs_fixed.py
  └─ ablation_synthetic_settings.py
```

---

## 各模块说明

## 1. 主入口

### [main.py](../../main.py)

作用：

- 统一项目运行入口
- 调度数据生成、训练、评估和演示流程

支持模式：

- `generate-data`
- `train`
- `evaluate`
- `demo`

主要流程：

1. 解析命令行参数
2. 准备或加载模拟数据文件
3. 构建 `LadderSelectionEnv`
4. 构建 `ActorCriticNetwork`
5. 构建 `PPOTrainer`
6. 根据模式执行不同流程

---

## 2. 数据模块

### [src/data/network_traces.py](../../src/data/network_traces.py)

作用：

- 定义模拟网络轨迹的数据结构
- 生成多种网络 profile
- 保存与加载轨迹文件
- 提供简单统计分析

核心对象：

- `Trace`
  - 表示一条网络轨迹
  - 字段包括 `trace_id / profile / time_ms / throughput_mbps`

- `SyntheticTraceGenerator`
  - 用来生成模拟轨迹
  - 支持的 profile 包括：
    - `low_stable`
    - `medium_variable`
    - `high_stable`
    - `bursty`
    - `periodic`

- `TraceAnalyzer`
  - 做基础统计和 burst 检测

- `TracePool`
  - 用于批量管理和采样轨迹

磁盘格式：

- 每条轨迹保存为一个 `.npz` 文件

---

## 3. 特征与视频 profile 模块

### [src/features/video_extractor.py](../../src/features/video_extractor.py)

作用：

- 定义视频 profile 数据结构
- 生成模拟视频特征、chunk size 和 VMAF
- 保存与加载视频 profile 文件

核心对象：

- `VideoProfile`
  - 表示一个视频在多个码率下的 profile
  - 包括：
    - `video_id`
    - `feature`
    - `chunk_sizes`
    - `vmaf`
    - `num_chunks`
    - `chunk_duration`

- `SyntheticVideoProfileGenerator`
  - 生成模拟视频 profile
  - 保证：
    - 码率越高，chunk size 越大
    - 码率越高，VMAF 越高
    - 高码率质量收益逐渐饱和

- `MockFeatureExtractor`
  - 为兼容接口保留的模拟特征提取器

- `FeatureCache`
  - 简单内存缓存

### [src/features/bandwidth_binning.py](../../src/features/bandwidth_binning.py)

作用：

- 把连续带宽样本转换成离散分布特征
- 供环境状态直接使用

核心对象：

- `LogarithmicBandwidthBinner`
  - 当前环境状态构建的主要带宽特征工具

- `AdaptiveBandwidthBinner`
  - 预备型实现，用于更灵活的分箱策略

---

## 4. 环境模块

### [src/environment/streaming_env.py](../../src/environment/streaming_env.py)

作用：

- 定义服务器端 ladder 强化学习环境

当前环境不是 Pensieve 式“客户端逐 chunk 选码率”的环境，而是：

> 智能体一次输出 12 维 logits `Z`，环境内部 Top-5 生成服务端码率阶梯，然后交给客户端 ABR 在这套阶梯上播放

核心对象：

- `LadderSelectionEnv`
- `LadderEvaluation`

环境行为：

1. `reset()`
   - 随机抽取当前视频
   - 随机抽取一组客户端轨迹
   - 将每条 trace 切分为 `history_traces` 和 `eval_traces`
   - 清空码率历史跟踪器

2. `step(action)`
   - 接收 12 维 logits `Z`
   - 环境内部执行 Top-5
   - 生成 `ladder_size=5` 的 ladder

3. 生成 ladder 后：
   - 调用 `ChunkLevelSimulator`
   - 在 `eval_traces` 上评估这套 ladder
   - 返回 reward

状态固定为 32 维，由以下部分组成：

- `B(8)`：基于 `history_traces` 历史观测窗口的带宽分布特征
- `H(12)`：码率历史分布特征
- `F(8)`：基于 `history_traces` 历史观测窗口的网络统计特征 `[min, p10, p25, p50, p75, p90, max, std]`
- `V(4)`：视频内容特征

Trace split 默认配置：

- `history_window_samples=10`
- `min_eval_samples=10`

奖励形式：

```text
reward = mean_qoe - lambda_f * std_qoe
```

---

## 5. 仿真模块

### [src/simulator/chunk_simulator.py](../../src/simulator/chunk_simulator.py)

作用：

- 在给定 ladder、视频 profile 和网络轨迹时模拟真实播放过程

核心对象：

- `MPCABR`
  - 轻量级客户端 ABR 逻辑

- `ChunkLevelSimulator`
  - 执行单客户端和多客户端播放仿真

- `SessionMetrics`
  - 单客户端播放结果

- `AggregateMetrics`
  - 多客户端聚合指标

仿真包含：

- 下载时间计算
- RTT 开销
- buffer 演化
- rebuffer 统计
- bitrate history
- quality history
- smoothness
- QoE

---

## 6. 模型模块

### [src/models/actor_critic.py](../../src/models/actor_critic.py)

作用：

- 定义 PPO 训练用的 Actor-Critic 网络

结构说明：

- 共享 backbone
- `policy_head` 输出动作 logits
- `value_head` 输出状态价值

核心方法：

- `forward`
- `distribution`
- `act`
- `evaluate_actions`
- `save`
- `load`

当前动作空间是离散码率候选集合，动作掩码用于屏蔽非法动作。

---

## 7. 训练模块

### [src/training/ppo_trainer.py](../../src/training/ppo_trainer.py)

作用：

- 实现 PPO 训练器

核心流程：

1. `collect_rollouts`
   - 与环境交互
   - 收集若干 episode 数据

2. `_compute_returns_advantages`
   - 使用 GAE 计算 returns 和 advantages

3. `update`
   - 使用 PPO clipping 更新模型参数

4. `evaluate`
   - 用确定性策略评估当前模型

### [src/training/a3c_trainer.py](../../src/training/a3c_trainer.py)

作用：

- 当前只是兼容层
- 保留 `A3CTrainer` 这个旧名字
- 实际行为等同于 `PPOTrainer`

---

## 8. 实验脚本

### [experiments/train_ladder_policy.py](../../experiments/train_ladder_policy.py)

作用：

- 单独运行训练实验

### [experiments/evaluate_dynamic_vs_fixed.py](../../experiments/evaluate_dynamic_vs_fixed.py)

作用：

- 比较动态策略和固定基线

当前比较的主要对象：

- `dynamic_rl`
- `fixed_pensieve_style`
- `fixed_equal_spaced`
- `random_ladder`

### [experiments/ablation_synthetic_settings.py](../../experiments/ablation_synthetic_settings.py)

作用：

- 观察 `min_spacing_kbps` 和 `min_coverage_kbps` 对训练结果的影响

---

## 9. 测试模块

### [tests/test_synthetic_pipeline.py](../../tests/test_synthetic_pipeline.py)

作用：

- 覆盖当前 synthetic MVP 的最小测试闭环

测试内容包括：

- 轨迹生成正确性
- 视频 profile 单调性
- 数据保存/加载
- 固定 ladder 播放仿真
- 环境 mask 约束
- reward 有效性
- PPO smoke training

---

## 当前运行方式

### 生成数据

```bash
python main.py --mode generate-data
```

### 训练

```bash
python main.py --mode train
```

### 评估

```bash
python main.py --mode evaluate
```

### 演示

```bash
python main.py --mode demo
```

### 运行测试

```bash
python -m unittest tests.test_synthetic_pipeline
```

---

## 当前未实现或仅预留模块

下面这些内容现在还不是项目的有效主线，只是预留目录或后续扩展方向：

- `src/abr_algorithms/`
- `src/server/`
- `src/utils/`
- 真实视频特征提取
- 真实 VMAF 计算
- Mahimahi 集成
- 在线部署接口

因此阅读代码时，建议优先关注：

- `src/data/network_traces.py`
- `src/features/video_extractor.py`
- `src/features/bandwidth_binning.py`
- `src/environment/streaming_env.py`
- `src/simulator/chunk_simulator.py`
- `src/models/actor_critic.py`
- `src/training/ppo_trainer.py`

---

## 建议阅读顺序

如果你想快速理解当前项目，建议按下面顺序读代码：

1. `README.md`
2. `main.py`
3. `src/data/network_traces.py`
4. `src/features/video_extractor.py`
5. `src/simulator/chunk_simulator.py`
6. `src/environment/streaming_env.py`
7. `src/models/actor_critic.py`
8. `src/training/ppo_trainer.py`
9. `experiments/evaluate_dynamic_vs_fixed.py`
10. `tests/test_synthetic_pipeline.py`

---

## 小结

当前代码框架已经具备完整的研究型强化学习闭环：

- 有数据
- 有状态
- 有动作
- 有环境
- 有播放仿真
- 有 reward
- 有训练
- 有评估
- 有测试

它适合做论文原型验证，也适合作为后续接入真实 trace 和真实视频数据的基础框架。
