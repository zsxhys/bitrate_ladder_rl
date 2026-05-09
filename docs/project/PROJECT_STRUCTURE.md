# 项目结构说明

## 当前真实目录树

下面的目录树以当前仓库中**实际存在并使用中的文件**为准。

```text
bitrate_ladder_rl/
├── configs/
│   ├── bitrates_config.yaml
│   ├── default.yaml
│   ├── env_config.yaml
│   ├── model_config.yaml
│   └── real_chunk.yaml
├── data/
│   ├── network_traces/
│   ├── synthetic/
│   └── videos/
├── docs/
│   ├── README.md
│   ├── development/
│   ├── paper/
│   ├── presentation/
│   └── project/
├── experiments/
│   ├── __init__.py
│   ├── ablation_synthetic_settings.py
│   ├── evaluate_dynamic_vs_fixed.py
│   └── train_ladder_policy.py
├── results/
│   ├── analysis/
│   ├── data/
│   ├── plots/
│   └── synthetic_ppo.pt
├── src/
│   ├── __init__.py
│   ├── abr_algorithms/
│   │   └── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   └── network_traces.py
│   ├── environment/
│   │   ├── __init__.py
│   │   └── streaming_env.py
│   ├── features/
│   │   ├── __init__.py
│   │   ├── bandwidth_binning.py
│   │   ├── bitrate_history.py
│   │   ├── chunk_profile_loader.py
│   │   ├── network_predictor.py
│   │   └── video_extractor.py
│   ├── models/
│   │   ├── __init__.py
│   │   └── actor_critic.py
│   ├── server/
│   │   └── __init__.py
│   ├── simulator/
│   │   ├── __init__.py
│   │   └── chunk_simulator.py
│   ├── training/
│   │   ├── __init__.py
│   │   ├── a3c_trainer.py
│   │   └── ppo_trainer.py
│   └── utils/
│       └── __init__.py
├── tests/
│   ├── __init__.py
│   ├── test_real_chunk_pipeline.py
│   └── test_synthetic_pipeline.py
├── AGENTS.md
├── CLAUDE.md
├── README.md
├── main.py
├── requirements.txt
└── setup.py
```

---

## 根目录文件作用

### [main.py](../../main.py)

项目统一入口，支持：

- 生成模拟数据
- 训练 PPO
- 评估策略
- 演示一次完整决策

### [README.md](../../README.md)

项目总说明，面向快速理解和使用。

### [CODE_GUIDE.md](../development/CODE_GUIDE.md)

代码层面的说明文档，解释主要模块、调用关系和推荐阅读顺序。

### [PROJECT_STRUCTURE.md](./PROJECT_STRUCTURE.md)

当前这份文档，聚焦目录结构和文件职责。

### [setup.py](../../setup.py)

项目打包配置。

### [requirements.txt](../../requirements.txt)

依赖说明。

---

## 各目录作用

## 1. `configs/`

作用：

- 保存环境参数、模型参数和码率相关配置
- 当前代码主流程没有完全配置驱动化，但这些文件仍然可作为实验参数参考

当前文件：

- `bitrates_config.yaml`
- `env_config.yaml`
- `model_config.yaml`

---

## 2. `data/`

作用：

- 保存数据文件和相关中间产物

当前子目录说明：

- `features/`
  - 预留给未来的真实视频特征或缓存特征

- `models/`
  - 预留给模型或外部数据

- `network_traces/`
  - 预留给未来的真实网络轨迹数据

- `videos/`
  - 预留给未来的真实视频文件

---

## 3. `experiments/`

作用：

- 保存论文实验入口脚本
- 更偏实验驱动，而不是底层可复用模块

当前文件说明：

### [experiments/train_ladder_policy.py](../../experiments/train_ladder_policy.py)

作用：

- 加载或生成模拟数据
- 构建环境和模型
- 运行 PPO 训练

### [experiments/evaluate_dynamic_vs_fixed.py](../../experiments/evaluate_dynamic_vs_fixed.py)

作用：

- 对比动态 RL ladder 和多种固定基线

### [experiments/ablation_synthetic_settings.py](../../experiments/ablation_synthetic_settings.py)

作用：

- 对约束参数做小规模消融实验

### [experiments/__init__.py](../../experiments/__init__.py)

作用：

- 标记实验脚本包，并提供简单包说明

---

## 4. `results/`

作用：

- 保存训练好的模型和实验结果输出

当前文件说明：

- `synthetic_ppo.pt`
  - 当前训练得到的 PPO 模型参数文件

- `data/`
  - 预留给实验输出或缓存结果

---

## 5. `src/`

作用：

- 项目核心源码目录
- 所有可复用运行时模块都应该优先放在这里

### [src/__init__.py](../../src/__init__.py)

作用：

- 主包入口
- 导出核心组件，方便统一导入

---

## 5.1 `src/data/`

作用：

- 放数据对象与数据生成/加载逻辑

### [src/data/network_traces.py](../../src/data/network_traces.py)

作用：

- 定义 `Trace`
- 定义 `SyntheticTraceGenerator`
- 保存和加载轨迹文件
- 轨迹统计分析

### [src/data/__init__.py](../../src/data/__init__.py)

作用：

- 数据子包入口

---

## 5.2 `src/features/`

作用：

- 放状态构造相关特征和模拟视频 profile 逻辑

### [src/features/bandwidth_binning.py](../../src/features/bandwidth_binning.py)

作用：

- 对网络带宽做对数分箱
- 输出环境需要的分布特征

### [src/features/video_extractor.py](../../src/features/video_extractor.py)

作用：

- 定义 `VideoProfile`
- 定义 `SyntheticVideoProfileGenerator`
- 保存和加载视频 profile 文件

### [src/features/__init__.py](../../src/features/__init__.py)

作用：

- 特征子包入口

---

## 5.3 `src/environment/`

作用：

- 放强化学习环境

### [src/environment/streaming_env.py](../../src/environment/streaming_env.py)

作用：

- 定义 `LadderSelectionEnv`
- 管理状态、动作 mask、reward 和 ladder 评估逻辑

### [src/environment/__init__.py](../../src/environment/__init__.py)

作用：

- 环境子包入口

---

## 5.4 `src/simulator/`

作用：

- 放播放仿真逻辑

### [src/simulator/chunk_simulator.py](../../src/simulator/chunk_simulator.py)

作用：

- 定义 `ChunkLevelSimulator`
- 定义 `MPCABR`
- 计算下载时间、buffer、rebuffer、QoE 和聚合指标

### [src/simulator/__init__.py](../../src/simulator/__init__.py)

作用：

- 仿真子包入口

---

## 5.5 `src/models/`

作用：

- 放神经网络模型

### [src/models/actor_critic.py](../../src/models/actor_critic.py)

作用：

- 定义 `ActorCriticNetwork`
- 提供策略分布、动作选择和值函数估计

### [src/models/__init__.py](../../src/models/__init__.py)

作用：

- 模型子包入口

---

## 5.6 `src/training/`

作用：

- 放训练器和训练算法

### [src/training/ppo_trainer.py](../../src/training/ppo_trainer.py)

作用：

- 定义 `PPOTrainer`
- 实现 rollout 收集、GAE、PPO 更新和评估

### [src/training/a3c_trainer.py](../../src/training/a3c_trainer.py)

作用：

- 保留 `A3CTrainer` 兼容入口
- 当前实际行为等价于 `PPOTrainer`

### [src/training/__init__.py](../../src/training/__init__.py)

作用：

- 训练子包入口

---

## 5.7 `src/abr_algorithms/`

作用：

- 预留给未来的独立客户端 ABR 算法实现

当前文件：

### [src/abr_algorithms/__init__.py](../../src/abr_algorithms/__init__.py)

作用：

- 占位文件

说明：

- 目前真实运行中的 MPC ABR 实现在 `src/simulator/chunk_simulator.py`
- 后续若拆分独立 BOLA、Pensieve、RobustMPC，可放在这里

---

## 5.8 `src/server/`

作用：

- 预留给未来的在线服务端逻辑

当前文件：

### [src/server/__init__.py](../../src/server/__init__.py)

作用：

- 占位文件

---

## 5.9 `src/utils/`

作用：

- 预留给未来的通用工具函数

当前文件：

### [src/utils/__init__.py](../../src/utils/__init__.py)

作用：

- 占位文件

---

## 6. `tests/`

作用：

- 存放单元测试和小规模集成测试

### [tests/test_synthetic_pipeline.py](../../tests/test_synthetic_pipeline.py)

作用：

- 验证 synthetic MVP 的关键闭环是否正常

覆盖内容：

- 数据生成
- 数据保存/加载
- 播放仿真
- 强化学习环境
- PPO smoke training

### [tests/__init__.py](../../tests/__init__.py)

作用：

- 测试包入口

---

## 当前文件放置原则

为了让项目结构保持清晰，当前采用下面的放置规则：

- 根目录：
  - 放入口文件、说明文档、依赖和配置

- `src/`：
  - 放所有核心可复用代码

- `experiments/`：
  - 放论文实验入口脚本

- `tests/`：
  - 放测试

- `data/`：
  - 放数据文件

- `results/`：
  - 放训练结果和模型文件

---

## 当前结构与未来扩展

当前结构已经适合第一阶段研究原型，但后续如果接入真实数据，推荐继续按下面方向扩展：

- 在 `src/data/` 增加真实 trace loader
- 在 `src/features/` 增加真实视频特征 / VMAF 构建
- 在 `src/abr_algorithms/` 增加独立 BOLA / Pensieve / RobustMPC
- 在 `src/server/` 增加部署接口
- 在 `src/utils/` 增加日志、可视化和配置辅助工具

---

## 小结

当前项目结构已经从“早期大蓝图”收敛为“可运行的 synthetic MVP”结构：

- 目录层次更清晰
- 核心代码集中在 `src/`
- 文档和代码状态一致
- 适合继续做论文实验和后续真实数据扩展
