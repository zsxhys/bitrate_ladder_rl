# Bitrate Ladder RL

> 基于模拟数据的服务器端码率阶梯强化学习研究原型

## 项目简介

本项目是一个面向论文实验的强化学习视频流媒体研究原型，当前聚焦于：

- 使用**模拟网络轨迹**和**模拟视频 profile**
- 在服务器端通过强化学习动态生成一组码率阶梯（bitrate ladder）
- 在客户端使用轻量级 **MPC ABR** 在该 ladder 上进行 chunk 级播放选择
- 通过 QoE、重缓冲、平滑度、存储成本等指标构造 reward，训练 PPO 策略

当前版本不是完整生产系统，而是一个已经可运行、可训练、可评估的 **synthetic-data MVP**。

---

## 当前实现的核心流程

```text
模拟网络轨迹生成/加载
        +
模拟视频 profile 生成/加载
        ↓
LadderSelectionEnv
        ↓
Actor-Critic 策略网络
        ↓
PPO 训练器
        ↓
Chunk 级播放仿真 + MPC ABR
        ↓
QoE / Rebuffer / Smoothness / Storage Cost
        ↓
Reward 回传给 PPO
```

---

## 当前项目特点

- 使用 `SyntheticTraceGenerator` 生成多种网络条件
- 使用 `SyntheticVideoProfileGenerator` 生成模拟视频内容特征、chunk size 和 VMAF
- 支持先**生成数据文件并保存**，再由训练/评估流程加载
- 环境为**服务器端 ladder 逐步选择环境**
- 动作受 `action mask` 限制，保证 ladder 严格递增且满足最小间隔
- 使用 `PPOTrainer` 训练 `ActorCriticNetwork`
- 提供训练、评估、消融和测试脚本

---

## 当前目录结构

```text
bitrate_ladder_rl/
├── configs/                      # 配置文件（当前主要作为参数参考）
├── data/                         # 保存生成的数据文件
├── docs/                         # 项目、开发、论文和汇报文档
│   ├── README.md                 # 文档索引
│   ├── project/                  # 项目结构说明
│   ├── development/              # 代码说明、开发计划和 Git/Codex 线程规则
│   ├── paper/                    # 论文方案与实现对齐文档
│   └── presentation/             # 汇报材料目录（当前无跟踪文件）
├── experiments/                  # 训练/评估/消融实验脚本
├── results/                      # 模型权重与结果输出
├── src/                          # 核心源码包
│   ├── data/                     # 模拟网络轨迹生成、保存、加载
│   ├── features/                 # 带宽分箱、模拟视频 profile 生成
│   ├── environment/              # 服务器端 ladder 强化学习环境
│   ├── simulator/                # chunk 级播放仿真与 MPC ABR
│   ├── models/                   # Actor-Critic 网络
│   ├── training/                 # PPO 训练器
│   ├── abr_algorithms/           # 预留给后续客户端 ABR 基线
│   ├── server/                   # 预留给后续在线服务逻辑
│   └── utils/                    # 预留给后续通用工具
├── tests/                        # 单元测试和 smoke test
├── main.py                       # 项目主入口
├── AGENTS.md                     # Codex 开发规则
├── CLAUDE.md                     # Claude Code 工作说明
├── README.md                     # 项目总说明
├── requirements.txt              # 依赖列表
└── setup.py                      # 打包配置
```

---

## 关键文件说明

### 入口与实验

- [main.py](./main.py)
  - 项目统一入口
  - 支持 `generate-data / train / evaluate / demo`

- [experiments/train_ladder_policy.py](./experiments/train_ladder_policy.py)
  - 训练动态 ladder 策略

- [experiments/evaluate_dynamic_vs_fixed.py](./experiments/evaluate_dynamic_vs_fixed.py)
  - 对比 `dynamic_rl / fixed_pensieve_style / fixed_equal_spaced / random_ladder`

- [experiments/ablation_synthetic_settings.py](./experiments/ablation_synthetic_settings.py)
  - 比较不同 spacing / coverage 约束对结果的影响

### 数据与特征

- [src/data/network_traces.py](./src/data/network_traces.py)
  - `Trace`
  - `SyntheticTraceGenerator`
  - 轨迹保存与加载

- [src/features/video_extractor.py](./src/features/video_extractor.py)
  - `VideoProfile`
  - `SyntheticVideoProfileGenerator`
  - 视频 profile 保存与加载

- [src/features/bandwidth_binning.py](./src/features/bandwidth_binning.py)
  - 对数分箱带宽统计
  - 生成环境状态中的网络分布特征

### 环境、仿真与训练

- [src/environment/streaming_env.py](./src/environment/streaming_env.py)
  - `LadderSelectionEnv`
  - 定义状态、动作、mask、reward 和 ladder 评估逻辑

- [src/simulator/chunk_simulator.py](./src/simulator/chunk_simulator.py)
  - `ChunkLevelSimulator`
  - `MPCABR`
  - 模拟 chunk 下载、buffer 变化、重缓冲、质量和平滑度

- [src/models/actor_critic.py](./src/models/actor_critic.py)
  - `ActorCriticNetwork`

- [src/training/ppo_trainer.py](./src/training/ppo_trainer.py)
  - `PPOTrainer`

### 测试

- [tests/test_synthetic_pipeline.py](./tests/test_synthetic_pipeline.py)
  - 覆盖 synthetic 数据生成、仿真、环境和 PPO smoke test

---

## 安装

### 环境要求

- Python >= 3.9
- NumPy
- PyTorch

### 安装依赖

```bash
cd bitrate_ladder_rl
pip install -r requirements.txt
```

如果你希望按包方式安装，也可以执行：

```bash
python setup.py install
```

---

## 快速开始

### 1. 生成模拟数据文件

```bash
python main.py --mode generate-data --num-traces 32 --num-videos 12
```

默认会把数据保存到：

```text
data/synthetic/
├── traces/
└── video_profiles/
```

如果想强制重新生成：

```bash
python main.py --mode generate-data --regenerate-data
```

### 2. 训练 PPO 模型

```bash
python main.py --mode train --updates 30 --episodes-per-update 12
```

默认模型会保存到：

```text
results/synthetic_ppo.pt
```

### 3. 评估模型

```bash
python main.py --mode evaluate
```

### 4. 演示一次完整决策流程

```bash
python main.py --mode demo
```

---

## 独立实验脚本

### 训练实验

```bash
python experiments/train_ladder_policy.py
```

### 动态 ladder 与固定基线比较

```bash
python experiments/evaluate_dynamic_vs_fixed.py
```

### 消融实验

```bash
python experiments/ablation_synthetic_settings.py
```

---

## 测试

运行测试：

```bash
python -m unittest tests.test_synthetic_pipeline
```

当前测试覆盖：

- synthetic trace 生成
- synthetic video profile 单调性
- 数据保存与加载
- 固定 ladder 下的 chunk 仿真
- 环境动作 mask 约束
- reward 聚合有效性
- PPO smoke training

---

## 当前强化学习建模方式

### 状态

环境观测固定为 32 维，由以下部分拼接而成：

- `B(8)`：基于历史观测窗口 `history_traces` 的带宽分布对数分箱特征
- `H(12)`：码率历史分布特征
- `F(8)`：基于历史观测窗口 `history_traces` 的网络统计特征，具体为 `[min, p10, p25, p50, p75, p90, max, std]`
- `V(4)`：模拟视频内容特征

Trace split 语义：

- `history_traces` 用于构造 `B(8)` 和 `F(8)`
- `eval_traces` 用于 simulator reward evaluation
- 默认 `history_window_samples=10`
- 默认 `min_eval_samples=10`

### 动作

- actor 输出 12 维 logits `Z`
- 环境内部对 `Z` 执行 Top-5，生成 `ladder_size=5` 的 bitrate ladder

### 奖励

奖励来自完整 ladder 的多客户端播放仿真结果，当前形式为：

```text
reward = mean_qoe - lambda_f * std_qoe
```

其中 QoE 由平均质量、重缓冲和平滑度共同决定。

---

## 当前数据格式

### Trace

`SyntheticTraceGenerator` 生成的轨迹对象包含：

- `trace_id`
- `profile`
- `time_ms`
- `throughput_mbps`

### VideoProfile

`SyntheticVideoProfileGenerator` 生成的视频 profile 包含：

- `video_id`
- `feature`
- `chunk_sizes[bitrate][chunk]`
- `vmaf[bitrate][chunk]`
- `num_chunks`
- `chunk_duration`

---

## 当前与完整系统的差别

当前版本已经实现了研究闭环，但仍然是**第一阶段原型**。尚未实现或仅预留的位置包括：

- 真实网络轨迹接入
- 真实视频编码 / 真实 VMAF 数据链
- 独立的客户端 ABR 算法包实现
- 在线服务端部署逻辑
- Mahimahi 或真实播放器联调

换句话说，现在这个仓库更准确的定位是：

> 一个基于 synthetic data 的服务器端码率阶梯强化学习研究原型

而不是完整生产级流媒体系统。

---

## 适合的使用方式

这个项目当前最适合用于：

- 论文实验原型验证
- 强化学习环境与 reward 设计调试
- synthetic 条件下的基线比较
- 后续迁移到真实网络轨迹 / 真实视频数据前的架构预演

---

## 后续扩展建议

如果你准备继续往论文实验推进，建议按下面顺序扩展：

1. 保持当前 synthetic 闭环稳定
2. 替换 `SyntheticTraceGenerator` 为真实 trace loader
3. 替换 `SyntheticVideoProfileGenerator` 为真实视频 profile 构建流程
4. 在 `src/abr_algorithms/` 中加入独立的 `BOLA / Pensieve / RobustMPC`
5. 在 `src/server/` 中补充服务端下发与反馈逻辑

---

## 参考来源

- [Pensieve](https://github.com/hongzimao/pensieve)
- [DeepLadder](https://github.com/thu-media/deepladder)

---

## 当前版本信息

- 版本：`0.2.0`
- 类型：`synthetic-data MVP`
- 训练算法：`PPO`
- 环境类型：`服务器端 ladder selection`
