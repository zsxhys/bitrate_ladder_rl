# 强化学习驱动的视频流媒体码率阶梯优化项目介绍

## 1. 项目概述

### 1.1 研究背景

在自适应视频流媒体系统中，客户端通常需要根据当前网络状态动态选择合适的播放码率，以在视频质量和播放流畅性之间取得平衡。传统研究大多聚焦于客户端 ABR 算法，即研究客户端在每个 chunk 到来时如何选择“下一块”的码率，例如 Pensieve 这一类工作。

本项目关注的问题与传统 ABR 不同。项目的核心目标不是直接替客户端逐块选码率，而是站在服务器端，研究：

**在给定一组用户网络条件和视频内容特征的情况下，服务器应如何动态生成一组更优的码率阶梯集合（bitrate ladder），从而使客户端在该集合上进行自适应码率选择时获得更高的整体 QoE。**

换句话说，本项目研究的是：

- 不是“客户端下一块选哪个码率”
- 而是“服务器应该给客户端提供怎样的一组候选码率集合”

因此，这个工作更准确地说属于：

- 码率阶梯优化问题
- QoE 驱动的组合优化问题
- 服务器端与客户端协同优化问题

### 1.2 项目当前定位

当前项目已经实现为一个**可运行的强化学习研究原型系统**，具备完整闭环：

- 网络轨迹输入
- 视频内容 profile 输入
- 服务器端 RL 环境构建
- 强化学习策略输出码率阶梯集合
- 客户端在该集合上执行 ABR
- Chunk 级播放仿真
- QoE 与奖励计算
- PPO 训练更新
- 实验评估与指标可视化

当前系统仍处于“论文原型阶段”，即：

- 网络侧已支持 synthetic 和真实 DeepLadder trace
- 视频侧仍主要使用 synthetic video profile
- 客户端 ABR 当前主要为轻量 MPC
- 环境和状态设计已可运行，但还不是最终论文版完整状态

---

## 2. 项目总体架构

### 2.1 总体模块划分

项目当前主要由以下模块构成：

1. 网络轨迹数据模块  
2. 视频内容特征与视频 profile 模块  
3. 服务器端强化学习环境模块  
4. 客户端 ABR 决策模块  
5. Chunk 级流媒体播放仿真模块  
6. Actor-Critic + PPO 训练模块  
7. 实验与评估模块  

### 2.2 当前项目目录与模块对应关系

#### 主入口

- [main.py](D:\table\test\bitrate_ladder_rl\main.py)  
  项目统一入口，负责数据准备、训练、评估、演示。

#### 数据与特征

- [network_traces.py](D:\table\test\bitrate_ladder_rl\src\data\network_traces.py)  
  负责 synthetic 轨迹生成、真实 DeepLadder 轨迹加载、轨迹保存与读取。

- [video_extractor.py](D:\table\test\bitrate_ladder_rl\src\features\video_extractor.py)  
  负责 synthetic video profile 生成，包括视频特征、chunk size、VMAF。

- [bandwidth_binning.py](D:\table\test\bitrate_ladder_rl\src\features\bandwidth_binning.py)  
  负责带宽分箱，将轨迹统计为适合 RL 使用的带宽状态特征。

#### 环境与仿真

- [streaming_env.py](D:\table\test\bitrate_ladder_rl\src\environment\streaming_env.py)  
  服务器端 RL 环境，负责状态构造、动作解释、合法性检查、奖励计算。

- [chunk_simulator.py](D:\table\test\bitrate_ladder_rl\src\simulator\chunk_simulator.py)  
  负责 chunk 级播放仿真，包括 buffer、rebuffer、QoE 和多客户端聚合。

#### 模型与训练

- [actor_critic.py](D:\table\test\bitrate_ladder_rl\src\models\actor_critic.py)  
  定义 Actor-Critic 网络结构。

- [ppo_trainer.py](D:\table\test\bitrate_ladder_rl\src\training\ppo_trainer.py)  
  实现 PPO 训练逻辑、评估逻辑以及训练曲线导出。

#### 实验模块

- [train_ladder_policy.py](D:\table\test\bitrate_ladder_rl\experiments\train_ladder_policy.py)  
  训练实验入口。

- [evaluate_dynamic_vs_fixed.py](D:\table\test\bitrate_ladder_rl\experiments\evaluate_dynamic_vs_fixed.py)  
  动态 ladder 与固定基线对比。

- [ablation_synthetic_settings.py](D:\table\test\bitrate_ladder_rl\experiments\ablation_synthetic_settings.py)  
  消融实验脚本。

#### 测试与结果

- [test_synthetic_pipeline.py](D:\table\test\bitrate_ladder_rl\tests\test_synthetic_pipeline.py)  
  覆盖数据、环境、仿真和 PPO 主链路的测试。

- [results](D:\table\test\bitrate_ladder_rl\results)  
  保存模型、训练历史、可视化曲线。

---

## 3. 系统运行流程

### 3.1 总体流程

当前系统流程可以概括为：

1. 读取网络轨迹数据  
2. 读取或生成视频 profile  
3. 构造服务器端 RL 状态  
4. Actor-Critic 网络输出整套 ladder 动作  
5. 环境检查 ladder 合法性  
6. 客户端在该 ladder 上执行 ABR 选择  
7. Chunk 级仿真器模拟完整播放过程  
8. 计算 QoE 和群体聚合指标  
9. 环境根据 QoE 构造 reward  
10. PPO 用 reward 更新策略  

### 3.2 文件级执行流程

#### 第一步：准备数据

由 [main.py](D:\table\test\bitrate_ladder_rl\main.py) 中的 `prepare_data()` 负责。

数据分为两类：

- 网络轨迹  
- 视频 profile  

网络轨迹支持两种来源：

- `synthetic`：由 [network_traces.py](D:\table\test\bitrate_ladder_rl\src\data\network_traces.py) 中的 `SyntheticTraceGenerator` 生成  
- `deepladder`：直接从 [data/network_traces](D:\table\test\bitrate_ladder_rl\data\network_traces) 读取真实两列轨迹  

视频 profile 当前统一来自 [video_extractor.py](D:\table\test\bitrate_ladder_rl\src\features\video_extractor.py) 中的 `SyntheticVideoProfileGenerator`。

#### 第二步：构造强化学习环境

由 [streaming_env.py](D:\table\test\bitrate_ladder_rl\src\environment\streaming_env.py) 中的 `LadderSelectionEnv` 完成。

`reset()` 会：

- 随机选一个视频 profile  
- 随机抽取若干客户端网络轨迹  
- 构造当前状态  

#### 第三步：策略网络输出动作

由 [actor_critic.py](D:\table\test\bitrate_ladder_rl\src\models\actor_critic.py) 中的 `ActorCriticNetwork.act()` 完成。

当前项目已经把动作设计改成：

**一次性输出整套 ladder，而不是逐步输出单个码率。**

模型会先对所有候选码率输出 logits，再在内部根据约束选出固定数量的码率索引组成 ladder。

#### 第四步：环境评估动作

在 [streaming_env.py](D:\table\test\bitrate_ladder_rl\src\environment\streaming_env.py) 的 `step()` 中：

- 把动作索引映射成实际码率集合
- 检查重复、递增、最小间隔、最小覆盖范围
- 如果合法，则进入 `evaluate_ladder()`

#### 第五步：客户端基于 ladder 做 ABR 决策

在 [chunk_simulator.py](D:\table\test\bitrate_ladder_rl\src\simulator\chunk_simulator.py) 中：

- 仿真器给客户端一组 ladder
- 客户端使用 `MPCABR` 从 ladder 中选择当前 chunk 的实际码率

#### 第六步：Chunk 级播放仿真

在 `simulate_session()` 中：

- 计算当前 chunk 下载时间
- 计算 rebuffer
- 更新 buffer
- 记录 bitrate、buffer、quality、throughput 历史
- 计算单客户端 QoE

#### 第七步：多客户端聚合与奖励构造

在 `simulate_multi_client()` 中：

- 对每个客户端轨迹分别仿真
- 聚合出 `mean_qoe`、`std_qoe` 等指标

在环境 `evaluate_ladder()` 中计算最终 reward：

```python
reward = mean_qoe - 0.1 * std_qoe - 0.05 * storage_cost + coverage_bonus
```

#### 第八步：PPO 更新

由 [ppo_trainer.py](D:\table\test\bitrate_ladder_rl\src\training\ppo_trainer.py) 完成：

- 收集 rollout
- 计算 advantage
- 按 PPO clipping 更新策略
- 保存最佳模型
- 输出训练曲线

---

## 4. 重点功能详解

### 4.1 网络轨迹数据模块

#### 当前实现

当前网络轨迹模块已经支持：

- synthetic trace
- 真实 DeepLadder trace

对应实现文件：
- [network_traces.py](D:\table\test\bitrate_ladder_rl\src\data\network_traces.py)

#### 数据结构

统一数据结构为 `Trace`：

- `trace_id`
- `profile`
- `time_ms`
- `throughput_mbps`

#### synthetic trace 的作用

synthetic trace 适合：

- 快速调试
- 可控实验
- 早期训练

它目前支持 5 类网络分布：

- 低带宽稳定
- 中带宽波动
- 高带宽稳定
- 突发拥塞
- 周期性变化

#### 真实 trace 的作用

真实轨迹来自 DeepLadder 数据，适合：

- 让训练与评估更接近真实网络条件
- 提高实验可信度

目前已支持：

- `train` split
- `test` split

---

### 4.2 视频内容特征与 video profile 模块

对应实现：
- [video_extractor.py](D:\table\test\bitrate_ladder_rl\src\features\video_extractor.py)

#### 当前 profile 内容

每个视频 profile 包括：

- 视频内容特征 `feature`
- 不同码率下每个 chunk 的大小 `chunk_sizes`
- 不同码率下每个 chunk 的 VMAF `vmaf`
- chunk 数量和时长

#### 当前视频特征

当前使用 4 维 synthetic 内容特征：

- `motion`
- `texture`
- `complexity`
- `brightness_variance`

#### 当前模块的意义

该模块的作用是为系统提供：

- 客户端下载时需要的 chunk size
- 质量计算时需要的 VMAF
- 服务器端状态构造时需要的视频内容特征

#### 当前模块的不足

当前 video profile 仍是 synthetic：

- 不是真实视频提取的特征
- 不是真实编码得到的 chunk size
- 不是真实测量得到的 VMAF

这是后续重点优化方向之一。

---

### 4.3 服务器端 RL 环境模块

对应实现：
- [streaming_env.py](D:\table\test\bitrate_ladder_rl\src\environment\streaming_env.py)

#### 当前环境的基本逻辑

环境把问题建模成：

**服务器根据当前状态，一次性输出一整套 bitrate ladder。**

这套 ladder 随后交给客户端进行 chunk 级播放仿真，并根据结果计算 reward。

#### 当前状态设计

当前状态由以下部分组成：

- 带宽分布 `bandwidth_dist`
- 吞吐统计 `throughput_summary`
- 上一轮 ladder `prev_ladder`
- 视频特征 `video_feature`

其中带宽分布通过 [bandwidth_binning.py](D:\table\test\bitrate_ladder_rl\src\features\bandwidth_binning.py) 实现对数分箱。

#### 当前动作设计

动作不是单个码率，而是：

**一整套 ladder 动作**

环境会检查：

- ladder 长度
- 是否重复
- 是否严格递增
- 相邻码率是否满足最小间隔
- 覆盖范围是否满足最小要求

#### 奖励函数

环境使用的奖励不是单客户端 QoE，而是系统级目标：

- 平均 QoE
- QoE 方差惩罚
- 存储成本惩罚
- 覆盖范围奖励

这使得系统优化目标不仅是“某个用户更爽”，而是“整体更优且更均衡”。

---

### 4.4 客户端 ABR 模块

对应实现：
- [chunk_simulator.py](D:\table\test\bitrate_ladder_rl\src\simulator\chunk_simulator.py)

当前客户端 ABR 使用：

- `MPCABR`

#### 输入

客户端 ABR 使用的信息包括：

- ladder 中可选码率集合
- 当前 buffer
- 历史吞吐量
- 当前 chunk 在不同码率下的大小
- 上一个 chunk 的码率

#### 输出

输出当前 chunk 的实际播放码率。

#### 作用

客户端 ABR 的意义在于：

- 服务器端只决定“候选码率集合”
- 客户端仍需根据自身 buffer 和吞吐情况选择具体码率

这正体现了本项目“服务器端 ladder 优化 + 客户端 ABR 选择”的核心结构。

---

### 4.5 Chunk 级播放仿真模块

对应实现：
- [chunk_simulator.py](D:\table\test\bitrate_ladder_rl\src\simulator\chunk_simulator.py)

#### 单客户端仿真

`simulate_session()` 负责单客户端完整播放过程：

- 遍历每个 chunk
- 客户端选择码率
- 按网络轨迹计算下载时间
- 计算 rebuffer
- 更新 buffer
- 记录播放历史
- 最后计算 QoE

#### 多客户端仿真

`simulate_multi_client()` 会：

- 对多个客户端轨迹分别执行单客户端仿真
- 聚合成平均 QoE、平均重缓冲、平均质量等群体指标

#### 当前 QoE 计算

项目当前 QoE 计算方式为：

```python
QoE = avg_quality - 4.3 * total_rebuffer - smoothness
```

其中：

- `avg_quality`：平均 VMAF / 100
- `total_rebuffer`：总卡顿时间
- `smoothness`：相邻质量变化惩罚

---

### 4.6 Actor-Critic + PPO 模块

对应实现：

- [actor_critic.py](D:\table\test\bitrate_ladder_rl\src\models\actor_critic.py)
- [ppo_trainer.py](D:\table\test\bitrate_ladder_rl\src\training\ppo_trainer.py)

#### 模型结构

`ActorCriticNetwork` 包含：

- 共享特征提取网络
- 策略头 `policy_head`
- 价值头 `value_head`

#### 训练流程

PPO 训练器会：

1. 调用环境采样若干 episode
2. 计算 `returns` 和 `advantages`
3. 用 PPO clipping 更新策略
4. 评估当前策略
5. 保存最佳模型
6. 输出训练曲线和图

#### 当前训练输出

当前训练结束后自动输出：

- `policy_loss`
- `value_loss`
- `entropy`
- `train_reward`
- `eval_reward`

并保存为图片和 JSON。

---

### 4.7 实验模块

#### 训练实验

- [train_ladder_policy.py](D:\table\test\bitrate_ladder_rl\experiments\train_ladder_policy.py)

用于训练 RL 策略，并输出模型和训练曲线。

#### 评估实验

- [evaluate_dynamic_vs_fixed.py](D:\table\test\bitrate_ladder_rl\experiments\evaluate_dynamic_vs_fixed.py)

用于比较：

- 动态 RL ladder
- 固定等间隔 ladder
- 近似 Pensieve 风格 ladder
- 随机 ladder

#### 消融实验

- [ablation_synthetic_settings.py](D:\table\test\bitrate_ladder_rl\experiments\ablation_synthetic_settings.py)

当前主要对环境约束做消融：

- 最小码率间隔
- 最小覆盖范围

---

## 5. 当前项目现状总结

### 5.1 当前已经具备的能力

目前项目已经实现：

- 完整的训练闭环
- synthetic + 真实 trace 支持
- 服务器端生成整套 ladder
- 客户端使用 MPC 执行 chunk 级码率选择
- 多客户端仿真与 QoE 聚合
- PPO 训练与评估
- 训练曲线与图像导出
- 基础实验与消融脚本

### 5.2 当前项目最值得强调的亮点

1. 研究对象明确  
   不再是传统客户端 ABR，而是服务器端 ladder 优化。

2. 动作设计符合研究目标  
   当前已实现“一次输出整套 ladder”。

3. 系统闭环已经成立  
   服务器、客户端、仿真器、训练器之间已形成完整闭环。

4. 已接入真实网络轨迹  
   这一点显著提高了实验可信度。

---

## 6. 当前项目存在的问题与不足

### 6.1 状态设计仍然偏简化

当前状态只包含：

- 带宽分布
- 吞吐统计
- 上一轮 ladder
- 视频特征

但原始研究设想中还包括：

- 客户端码率选择概率
- 历史多轮 ladder 表示
- 更细粒度的视频块特征
- 网络预测信息

### 6.2 视频侧仍主要是 synthetic

网络轨迹已经较真实，但视频 profile 仍然是 synthetic：

- synthetic 特征
- synthetic chunk size
- synthetic VMAF

这意味着当前系统是“真实网络 + 模拟视频”的混合环境。

### 6.3 客户端反馈仍然主要通过 reward 间接回传

当前已经实现：

- 客户端播放结果聚合成 reward

但尚未充分实现：

- 客户端各码率选择概率回流到服务器状态
- 更显式的反馈闭环

### 6.4 ABR baseline 还不够丰富

当前客户端主要使用 MPC。  
未来应继续加入：

- BOLA
- RobustMPC
- 其他固定策略

### 6.5 论文级实验体系还不够完整

当前已有训练、评估、消融，但还需要进一步补充：

- 多随机种子实验
- 更完整的 train/test 对照
- reward 敏感性分析
- state 设计消融

---

## 7. 后续优化方向

### 7.1 第一优先级：完善状态设计

建议优先修改：
- [streaming_env.py](D:\table\test\bitrate_ladder_rl\src\environment\streaming_env.py)
- [chunk_simulator.py](D:\table\test\bitrate_ladder_rl\src\simulator\chunk_simulator.py)

重点补充：

- 历史 ladder 表示
- 各码率被客户端选中的概率
- 更丰富的视频块特征

### 7.2 第二优先级：补强客户端反馈闭环

当前项目最值得增强的一点是：

**让客户端实际选择行为显式回流到服务器端状态。**

例如：

- 统计各码率被选中的次数
- 统计选择概率分布
- 将这些反馈加入下一轮状态

### 7.3 第三优先级：视频侧真实化

建议逐步用真实数据替换 synthetic video profile：

- 真实 chunk size
- 真实 VMAF
- 真实视频特征

### 7.4 第四优先级：完善实验与对照

建议进一步加入：

- 多 seed 训练
- 更多 ABR baseline
- reward 参数敏感性分析
- 状态特征消融

### 7.5 第五优先级：引入 Mahimahi 做更真实验证

后续可以采取：

- 训练仍在当前 Python 仿真器中完成
- 验证阶段使用 Mahimahi 做真实网络回放

这条路线与 Pensieve 的思路一致，也更适合论文后续扩展。

---

## 8. 给老师汇报时的建议讲解顺序

建议汇报顺序如下：

### 第一部分：先讲研究问题

先明确说明：

- 本项目不是传统 ABR
- 核心问题是服务器端如何动态生成码率阶梯

### 第二部分：再讲系统架构

用“数据 -> 状态 -> RL -> 客户端 ABR -> 仿真 -> reward -> PPO”的闭环方式说明。

### 第三部分：重点讲两个关键创新点

建议重点讲：

1. 一次性输出整套 ladder 的动作设计  
2. 服务器端 ladder 与客户端 ABR 耦合的训练闭环  

### 第四部分：讲当前已经完成的实现

这里重点强调：

- 真实网络轨迹已接入
- 训练评估已跑通
- 可输出图表和实验结果

### 第五部分：讲当前不足与下一步计划

重点说：

- 状态还需增强
- 视频 profile 还需真实化
- 客户端反馈还需显式进入状态
- 后续会补 Mahimahi 验证与更多基线

---

## 9. 可用于汇报的总结性表述

可以用下面这段作为最终总结：

> 当前项目已经完成了一个强化学习驱动的服务器端码率阶梯优化原型系统。系统能够结合网络轨迹和视频内容特征，动态生成一组候选码率阶梯，并通过客户端 ABR 与 chunk 级播放仿真计算 QoE 作为训练信号，使用 PPO 对策略进行优化。  
> 目前系统已经支持 synthetic 数据与真实 DeepLadder 网络轨迹，具备训练、评估、基线对比和基础消融能力。下一步工作的重点将放在状态设计增强、客户端反馈显式建模、视频侧真实数据接入以及更真实实验环境验证上，从而逐步将该原型系统提升为更加完整的论文实验平台。

