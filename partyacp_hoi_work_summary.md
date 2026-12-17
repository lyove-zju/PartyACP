# PartyACP 多刚体物体交互（HOI）扩展工作总结

## 单箱训练与深度观测

### Step 6 联合训练验收

在 `staggered_frame_03` 第 1584–1712 帧上，用低速平地第 1800 轮策略与 P1.5 世界模型初始化。保留 `xi` 与高度扫描归一化补偿，世界模型在线学习率为 0.0002。训练种子 42，64 个环境，150 轮。固定种子 101–108，各取 16 个首回合，箱重 3 kg，目标沿 −Y 推进 45 cm。

| 轮次 | 净推进 | 低速到位 | 过冲 ≥ 60 cm | 平均步数 | 存活超过 32 步 |
|---|---:|---:|---:|---:|---:|
| 0 | 11.58 cm | 5/128 | 0/128 | 102.40 | 100.00% |
| 50 | 14.44 cm | 9/128 | 4/128 | 72.77 | 99.22% |
| 100 | 32.00 cm | 18/128 | 16/128 | 74.74 | 97.66% |
| 150 | 37.13 cm | 25/128 | 30/128 | 77.89 | 100.00% |

第 150 轮通过单箱工程验收，作为 Step 7a 迁移起点。前 32 步预测软存活率为 99.53%，累计箱子奖励平均高估 0.22，推进平均低估 6.52 cm。相比历史 P2 第 50 轮，低速到位和过冲均增加 6 个回合。只有 17 个回合跟完整段参考，短时存活率不代表全程平衡能力。

### Step 7a 深度视觉冒烟

单箱任务支持两种策略输入。两者都使用真实箱子状态监督世界模型并构造训练用 Critic 特征。

| 任务 ID | Actor 输入 |
|---|---|
| `Instinct-ACP-Box-Track-G1-v1` | 本体感觉、地形扫描、参考接触、运动指令、24 维箱子与相对目标特征 |
| `Instinct-ACP-Depth-Box-Track-G1-v1` | 本体感觉、参考接触、运动指令、64 维深度编码 |

深度任务面向固定目标的单箱场景。真实策略使用深度历史栈，想象从回放图像编码的初始潜变量出发，后续各步由世界模型联合预测机器人、物体与视觉潜变量。编码器从深度重建损失学习，策略更新沿用 ACP 的潜变量梯度截断规则。由地形扫描模型迁移时，只保留策略中共享观测列与归一化统计，新增视觉列从零开始训练。训练用的箱子停稳速度尺度为 0.45 m/s，验收要求末帧距目标小于 0.15 m 且水平速率不超过 0.15 m/s。

使用已准备好的低速平地单片段数据集，以及相同机器人和动力学参数下的单箱策略与世界模型检查点，运行 Step 7a 冒烟。检查点须启用自由运动分支、简化碰撞球与几何辅助监督。

```bash
uv run python -m instinct_mj.scripts.acp.check_hoi_runner \
  "<prepared subset>" "<acp_state_N.pt>" "<new output directory>" \
  --prepared-subset --actor "<model_N.pt>" --depth \
  --num-envs 16 --iterations 20 --wm-amp bf16
```

验收文件 `smoke.json` 记录实际相机射线命中情况、视觉输入消融、动作路径一致性、参数更新和首步动作梯度。视觉输入改变动作只说明策略使用了图像，推箱表现仍需在独立回合中评估。

从第 150 轮的策略和世界模型迁移后，16 环境、20 轮 BF16 冒烟通过。前两轮仅更新世界模型。相机输入为 8 帧 20 × 30 深度图，采样画面中 79.69% 有射线命中箱子。策略直接推理与先编码再推理的最大动作差为 0，深度清零后动作平均绝对变化为 0.00409。回放包含 149/2304 条箱子接触转移，32 步想象的箱子奖励对首步动作的梯度范数为 3.307。编码器、解码器、世界模型、Actor 与 Critic 均有有限参数更新，PyTorch 峰值显存为 905.9 MiB。

用深度版 `model_20.pt` 在种子 101–108 上评估了 128 个首回合。平均推进 6.17 cm，中位数 3.25 cm，接触 71 次（按回合计），低速到位 2/128，过冲 0/128，平均 54.82 步，125 个回合超过 32 步。不同观测模式下相同种子生成的初始机器人状态存在差异，不能逐回合与 Step 6 配对归因。

### Step 7b 双路接触规划

高度图任务为 `Instinct-ACP-Box-Stage2-G1-v1`，深度任务为 `Instinct-ACP-Depth-Box-Stage2-G1-v1`。两者的规划器都读取 187 个地形点和 36 个箱面点。箱面位置、外法向与刚体表面速度均在扫描器估计的骨盆偏航坐标系中计算。真实采集使用当前仿真箱体状态，想象使用对应时刻的预测状态。深度 Tracker 不直接读取箱体状态，但其规划器仍有仿真提供的物体几何和速度。

后见标注在每个控制帧对齐同一时刻的净力和碰撞点。按三维力模长大于 1 N 判断接触，同一 link 同时接触两侧时选合力较大的一侧。切换接触来源也触发新接触。地面默认至少连续 10 帧，箱体允许 1 帧冲击。标签取后续 75 步内的下一次接触起点。回放中的 `target_object` 表示真实接触来源，最近邻落在箱面候选集的数量单独统计。多个历史帧可以指向同一次接触。

运行时将对应 Stage 1 的 `model_N.pt` 和 `acp_state_N.pt` 放在同一目录。以下为深度版示例，高度图版使用相应权重并去掉 `--depth`。

```bash
uv run python -m instinct_mj.scripts.acp.check_hoi_stage2 \
  "<prepared subset>" "<model_N.pt>" "<new output directory>" --depth
```

冒烟使用 16 个环境并保留全部已结束的回合，缩短观测和奖励退火周期。第 1 轮之后开始切换观测，第 3 轮之后开始切换奖励，两项各用 6 轮升至 1。规划器默认每轮更新 32 次，学习率 0.001。正式任务沿用成功回合筛选和 ACP 的长退火设置。规划器的 `planner_checkpoint` 可接受静态地形规划器或双路规划器权重。恢复 Stage 2 时，`--iterations` 指累计目标轮数。

#### Step 7b 冒烟结果

| 路径与统计区间 | 回放帧 | 真实箱体标签 | 最近邻在箱面的标签 | 命中的不同箱面点 | 同批回放损失 | 真实非零指令中来自箱面的数量 | 32 步想象非零指令 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 高度图 0→10 | 766 | 420 | 287 | 11/36 | 6.087 → 4.114 | 45/119 | 380 |
| 深度 10→20 | 1004 | 551 | 545 | 15/36 | 5.833 → 3.484 | 28/268 | 439 |

深度版前 10 轮使用每轮 4 次规划器更新，学习率 0.0001。虽然录得 697 个箱体标签，末批有效目标为 0。第 10 轮恢复后重采回放，采用上述加速冒烟参数继续到第 20 轮。高度图版直接从 Step 6 第 150 轮迁移。两条路径未改动 0.5 占用阈值，真实与想象目标写入误差均为 0。真实指令按环境、控制帧和 link 计数，想象统计取训练后 16 个起点各 32 步。损失为更新前后对各自相同回放数据的复算，不代表独立评估表现。两组采样和退火进度不同，不能按指令数量给两种观测方式排名。

### Stage 2 独立回合对照

每种 Tracker 在种子 101–108 上使用三个条件，各跑 128 个首回合。三组都先创建相同的模块再重置，同一观测模式内机器人和箱子初态最大绝对差为 2.39e−6 以内。本次重跑的 Stage 1 和历史表格采用不同的初始化流程，以下使用配对重跑的结果。高度图用 Step 6 第 150 轮和 Stage 2 第 10 轮，深度用 Step 7a 第 20 轮和 Stage 2 第 20 轮。

| Tracker | 权重和接触指令 | 净推进 | 到位 | 低速到位 | 过冲 | 平均步数 |
|---|---|---:|---:|---:|---:|---:|
| 高度图 | Stage 1 参考 | 36.67 cm | 31 | 30 | 29 | 77.87 |
| 高度图 | Stage 2 参考 | 26.90 cm | 33 | 17 | 8 | 72.22 |
| 高度图 | Stage 2 规划器 | 27.55 cm | 45 | 20 | 2 | 71.23 |
| 深度 | Stage 1 参考 | 6.14 cm | 2 | 2 | 0 | 54.77 |
| 深度 | Stage 2 参考 | 21.85 cm | 26 | 10 | 6 | 69.69 |
| 深度 | Stage 2 规划器 | 18.06 cm | 27 | 6 | 2 | 65.19 |

固定 Stage 2 权重切换指令后，高度图版低速到位新增 13 次、失去 10 次，深度版新增 5 次、失去 9 次。两种模式都减少了过冲。深度版相对 Stage 1 的推进增益不能单独归因于规划器。此对照只能检验推理时切换指令的影响，无法分离训练期间的规划器贡献。

```bash
uv run python -m instinct_mj.scripts.acp.eval_hoi_planner \
  "<prepared subset>" "<stage1 model>" "<stage2 model>" "<new output directory>" --depth
```

高度图评估去掉 `--depth`。每次实验使用独立输出目录，脚本会复用同路径下已完成的种子结果。

### Step 7c 单箱双 Critic

注册 `Instinct-ACP-Box-Stage3-G1-v1` 和 `Instinct-ACP-Depth-Box-Stage3-G1-v1`。从相应的 Stage 2 模型及同目录训练状态启动，保留 Actor、在线世界模型和双路规划器。沿用 3 kg 单箱、固定目标、参考时钟以及原有终止条件。两项任务共享单箱推演，不包含原版 Stage 3 的独立程序化导航场地或多箱交互。

- Vm 继承 Stage 2 的 Critic 参数，切换为只拟合机器人跟踪和规划接触回报。迁移初期仍需适应已拆分的目标。
- Vfs 独立初始化，拟合箱子的推进、到位、停稳三项回报。两个网络都读取包含箱体与目标的特权特征，各自计算末态价值、折扣上限、GAE 目标和回报标准差，分别优化。同一条推演的存活权重对两项回报都生效。
- Actor 在 Vfs 预热期间只跟随跟踪回报，之后对归一化的两项回报默认各赋一半权重。正式配置预热 500 轮，10 轮冒烟缩短为 2 轮，并沿用 Stage 2 冒烟的全回合标注和小批量设置。全程接入规划器，深度路径仍使用特权规划器。
- 回合过长会告警并记录丢弃数。监控箱体接触时分别统计控制步内峰值、末子步和积分后刷新时刻超过 1 N 的 link 数。末子步取 `force_history[:, :, 0]`。ACP 调用 `sim.forward()` 刷新积分后的状态，后见标注保留与接触点同时刻的刷新力。

```bash
uv run python -m instinct_mj.scripts.acp.check_hoi_stage3 \
  "<prepared subset>" "<stage2 model>" "<new output directory>" --depth
```

高度图冒烟去掉 `--depth`。脚本核对参数变化、首步动作梯度、分支价值上限和检查点恢复，并写入 `smoke.json`。

#### 双 Critic 冒烟结果

两条路径各 16 个环境、10 轮、32 步 BPTT。Vm 与 Vfs 价值上限分别为 23 和 110。两个 Critic、Actor、世界模型和规划器的参数均有有限更新，检查点重新载入后，模型参数、两套 Critic 优化器状态和回报标准差均逐项一致。没有录制溢出。未评估 Stage 3 策略的独立推箱成功率。

| Tracker | 跟踪回报对首步动作的梯度范数 | 目标回报对首步动作的梯度范数 | 峰值显存 MiB | 峰值触发 | 末子步触发 | 刷新后触发 |
|---|---:|---:|---:|---:|---:|---:|
| 高度图 | 1.608 | 3.664 | 953.6 | 103 | 69 | 67 |
| 深度 | 1.078 | 4.900 | 994.7 | 285 | 173 | 183 |

按控制步、环境和 link 计数，高度图与深度路径分别有 34/103、112/285 次峰值触发在末子步已消失。刷新时另有 14、33 次触发在此前的子步历史中没有超过阈值。后见标注还需要匹配点、来源筛选和回合过滤，这些差集不能直接解释成标签漏标率。若要恢复短冲量的接触点，应同步保留峰值子步的力和点位置。

## 早期验证记录

- 在 WSL 的 8 GB GPU 上，用真实 TerrainMotion 子集完成了 ACP 基线的 16 环境仿真和 10 轮训练。世界模型、Actor 和 Critic 均发生参数更新。
- 单箱场景通过独立重置、接触检测和 Replay Buffer 验证。单箱检查入口为 `python -m instinct_mj.scripts.acp.check_hoi_box <TerrainMotion目录>`。
- 用原生 MuJoCo 中带骨盆辅助的 G1 推箱场景采集 75 个完整回合、6,000 条转移，按回合划分 60 个训练和 15 个验证回合。随后从 488 个状态生成八步动作分叉，同一父回合的所有分支保留在同一集合。
- 在相同分叉数据上，Soft-OR 门控将 8 步静止漂移 RMSE 从 5.34 mm 降到 1.19 mm。推动段位置和速度误差分别比同轮动作屏蔽模型低 16.2% 和 12.8%。稳定接触的三档八步定向差分均为 39/40 同向。
- 门控默认关闭，旧检查点和静态世界模型热启动仍兼容。7 项 HOI 单测通过。
- Step 6 的单箱任务 `Instinct-ACP-Box-Track-G1-v1` 接入了 ACP Runner。Actor 和训练用 Critic 读取箱子状态及目标，世界模型联合拟合机器人、箱子和接触。在 16 环境下从静态 ACP 世界模型热启动，启用 BF16 网络计算和 32 步 BPTT，完成 10 轮冒烟训练。箱子奖励对首步动作的梯度有限且非零。此实验验证训练闭环，推箱成功率仍待评估。

复跑单箱冒烟时，使用原版 ACP 的 `acp_state_*.pt` 侧车检查点。脚本从完整 TerrainMotion 数据集选择平地片段，并核对真实箱子接触、参数更新和动作梯度。

```bash
uv run python -m instinct_mj.scripts.acp.check_hoi_runner \
  "<TerrainMotion dataset directory>" "<static ACP acp_state_*.pt>" "<output directory>"
```

以下为 `51bbefb` 阶段的初始实现记录。

## 1. 背景与技术路线

本项目基于 [project-instinct/InstinctMJ](https://github.com/project-instinct/InstinctMJ) 的 `acp` 分支进行二次开发，并已迁移至目标仓库 [lyove-zju/PartyACP](https://github.com/lyove-zju/PartyACP.git) 的 `main` 分支（当前最新提交：`51bbefb`）。

原 `acp` 分支已将 **ACP（Attention-based Contacts）** 的三阶段接触条件控制与 **SuperMimic** 的可微世界模型（BPTT + Critic 引导 + 深度视觉 Latent 隐空间）结合，但仅支持机器人自身与静态地形的交互。本次工作的目标是在保留原三阶段训练闭环的基础上，补齐**多刚体可移动物体交互（HOI，最多支持 $K$ 个物体）**能力。

### 核心设计决策

| 维度 | 选型方案 | 设计动机 |
| :--- | :--- | :--- |
| **交互对象规模** | 多刚体可移动物体（最多 $K$ 个，带 `obj_valid` 动态掩码） | 统一覆盖单物体（$K=1$）与多物体场景，无效物体位姿增量与注意力权重均被屏蔽 |
| **感知融合方式** | 跟踪器使用**深度视觉 Latent** + 规划器使用**高度图与物体 3D 表面点双路融合** | 深度 Latent 免去想象期渲染开销；3D 表面点解决 2.5D 高度图无法表征物体侧面/把手的局限 |
| **接触标注升级** | 三维合力模长判定（$\|\mathbf{F}_{xyz}\|_2 > 1\text{ N}$） | 兼容侧推、双手抱箱等水平力主导的交互，替代原有的单轴竖直力 $\|F_z\|$ 判定 |
| **模型迁移策略** | 零初始化扩展列与输出头（`load_from_static_wm` / `load_from_static_planner`） | 支持直接从静态地形 ACP 检查点热启动，避免从零重训机器人自身动力学 |

---

## 2. 已完成的仓库初始化与代码改动

### 2.1 仓库迁移与基线状态

* 从 `InstinctMJ` 的 `acp` 分支完整拉取历史（基线提交 `a79a540`），创建 `PartyACP` 的 `main` 分支并推送到 `https://github.com/lyove-zju/PartyACP.git`。
* 本次新增与修改共涉及 **7 个文件**（`+978 / -1` 行），所有文件均已通过 `python3 -m py_compile` 语法编译校验。

### 2.2 新增与修改模块清单

| 文件路径（相对 `src/instinct_mj/`） | 类型 | 核心内容与功能 |
| :--- | :--- | :--- |
| `rl/acp/hoi_world_model.py` | 新增 | `MultiObjectWorldModel`：在骨盆 yaw 局部系编码 $K$ 个物体不变特征（16 维位姿/速度/有效位 + 5 维静态属性），联合预测机器人速度增量、物体 6-DoF 速度增量（半隐式欧拉积分）、双通道接触 logits（对地形 / 对物体）与视觉 Latent 增量；含 `sample_box_surface_points`、`transform_object_surface_points`、`hoi_object_wm_loss` 与热启动函数 `load_from_static_wm` |
| `rl/acp/hoi_planner.py` | 新增 | `HoiAttentionContactPlanner`：保留原有 187 个地形高程点 CNN 分支，新增物体 3D 表面点编码器（坐标+法向+速度，9 维）与 `source_embed`，在 `187 + K*M` 个表面点上执行带 `key_padding_mask` 的 32 头交叉注意力；含 `decode_hoi`、`hoi_planner_loss` 与热启动函数 `load_from_static_planner` |
| `rl/acp/hoi_mdp.py` | 新增 | Stage 1/2 可微物体跟踪奖励 `hoi_object_tracking_rewards`（位置、朝向、线速度、角速度）；Stage 3 可微/精确双模式目标到达奖励 `hoi_object_goal_rewards`（`move_obj2goal`, `place_obj_at_goal`）；软/硬终止概率 `hoi_object_termination` 与特权 Critic 特征 `hoi_critic_features` |
| `rl/acp/hoi_config.py` | 新增 | `ACPHoiRunnerCfg`：定义 `max_objects`（默认 4）、`obj_points_per_face`（默认 6，即每物体 36 个表面点）、物体动力学与接触损失权重、HOI 奖励权重与热启动检查点路径 |
| `rl/acp/buffer.py` | 修改 | `ACPReplayBuffer` 增加可选参数 `max_objects` 与 `obj_prop_dim`（默认 0 保持完全向后兼容），开启后在 `window_keys` 和 `start_keys` 中自动存储 `obj_s`, `obj_s1`, `obj_valid`, `obj_props`, `contact_obj` |
| `rl/acp/hindsight.py` | 修改 | 新增 `label_episode_hoi`（基于三维合力模长判定接触起点）与 `HoiHindsightReplay`（存储地形点与物体 3D 表面点特征/坐标/掩码） |
| `scripts/acp/test_hoi.py` | 新增 | 纯 PyTorch 单元测试套件，覆盖物体状态编解码、世界模型掩码冻结与 BPTT 梯度反传、静态检查点热启动、双路规划器掩码注意力、水平推力后见标注及 Stage 3 奖励校验 |

---

## 3. 当前验证状态与待办事项

### 3.1 验证状态

* **已完成**：Git 历史完整性验证、本地分支克隆与远程推送（`origin/main`）、全部 7 个 Python 文件的 `py_compile` 语法编译检查。
* **当时待执行**：在配有 PyTorch 和 `mjlab` 的环境运行 `test_hoi.py`。当前进展见文首。

### 3.2 下一步工作路线

1. **运行阶段一单元测试（当前建议优先执行）**
   * 若已按 `InstinctMJ` 说明在同级目录准备好 `../mjlab` 并完成 `uv sync`：
     `uv run pytest src/instinct_mj/scripts/acp/test_hoi.py`
   * 若仅验证核心张量与梯度逻辑（无需 `mjlab`）：
     设置 `PYTHONPATH=src` 后运行 `pytest src/instinct_mj/scripts/acp/test_hoi.py`。
2. **Runner 集成（阶段二）**
   * 在 `rl/acp/runner.py` 与 `rl/acp/stage3_runner.py` 中新增或扩展 `HoiACPRunner` / `HoiACPStage3Runner`：数据采集阶段读取场景内 $K$ 个刚体状态与物体接触力，世界模型更新步联合优化机器人与物体 Bryson 损失，想象推演步同步推进 `(S_rob, S_obj, z)` 并接入 `hoi_mdp` 奖励与终止。
3. **仿真环境与任务注册（阶段三）**
   * 在 `tasks/acp/scene_cfg.py` 与 `acp_env_cfg.py` 中注册最多 $K$ 个可移动刚体实体（`RigidObject`）及接触传感器，确保物体碰撞几何加入深度相机组 `include_geom_groups=(0, 2)`，并对接 `HoiMotionSequence` 动捕数据，注册 `Instinct-ACP-HOI-Depth-Track-G1-v1` 等任务配置。
4. **数值一致性校验（Parity Check）与冒烟训练**
   * 仿照 `scripts/acp/check_stage3.py` 编写 HOI 版解析 MDP 校验脚本，在真实 MuJoCo rollout 上核对 `hoi_mdp` 与环境 `RewardManager` 的数值一致性；随后以 $K=1$ 在单卡上开展 Stage 1 冒烟训练。
