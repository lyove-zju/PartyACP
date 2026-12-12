# PartyACP 多刚体物体交互（HOI）扩展工作总结

## 最新验证进展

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
