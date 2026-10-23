# 六维传感器力三分支实验 v1

## 范围与基线

- 分支：`codex/wrench-role-branches`。
- 开发基点：`4c4e78f0ca05c5c893a59961eca6c5b7efe0484d`。
- 对照：55 条 raw_v3 数据的六维 Contact-prior，历史 20×10ms，固定 β=10。
- 首阶段已完成实现与短训练；用户随后授权启动 Contact/Motion × 两种历史的四组正式实验。
- 新架构标识：`act_aligned_contact_wrench_roles_v1`；旧架构默认路径和 checkpoint 参数名保持兼容。

## 信号含义

输入仍来自 `observations/ee_wrench`，顺序是 `[Fx,Fy,Fz,Tx,Ty,Tz]`。
按 `[0,1]` / `[2]` / `[3,4,5]` 分成 lateral / axial / moment。
原始数据、坐标系、时间戳、训练集标准化均沿用基线。

用户于 2026-10-23 明确确认 Z 轴与孔轴对齐，因此 Fx/Fy 为横向、Fz 为轴向。
坐标系仍为 `right_ft_measurement`，保留上游重力补偿数据；不附加孔壁、卡住或到底的真值标签，不进行坐标变换。

## 网络改动

`RoleForceEncoder` 为三个角色分别建立局部编码器。每组经过输入投影、时间编码、原有残差时间卷积，
对有效位置执行 mean/max/last，384→128 + ReLU + LayerNorm，得到一个 128 维角色特征。
三组拼接后 384→512 + LayerNorm，输出 `[B,H,512]`。
全空区间在融合后再次置零，空位置（包括中间缺口及 NaN 填充）始终由原 mask 排除。

历史与未来使用同一个三分支编码器实例及融合层，三个角色之间不共享参数。
历史 Transformer、视觉融合、策略 Transformer 和动作解码器沿用原结构。
20×10ms 历史的 H=20/S=8；4×50ms 历史的 H=4/S=20；未来始终为 20×10ms/S=8。
S 是容量，实际有效样本数与 mask 按原数据时间规则决定。

Contact posterior 仍构造 `[CLS,qpos,C0,...,C19]`，其中
`Ck = LayerNorm(action_token_k + fused_role_force_token_k)`。
仍输出一个 32 维高斯隐变量；训练使用 posterior 采样；条件 prior 的输入和梯度隔离规则不变。
验证使用 `prior_mean`，`zero` 只记录为对照。推理函数不接受未来标签。

`RoleForceHeads` 为每组建立独立的 512→128 + ReLU 适配器；每组特征共同供给端点和区间输出层。
按原顺序拼回 `pred_force=[B,20,6]` 和 `pred_force_highrate=[B,20,8,6]`。
动作输出仍为 `[B,20,7]`。

## 损失及训练条件

原损失函数未改：

`L = L_action + L_endpoint + 0.5 L_interval + 10 KL(q||N(0,I)) + KL(stopgrad(q)||p)`。

六维拼接输出直接进入原 criterion；端点有效标量平均、区间均衡和采样 mask 不变。
诊断项的等价关系为 `L6 = (1/3)L_lateral + (1/6)L_axial + (1/2)L_moment`。
新增诊断项不重复加入总损失，不参与早停或最佳 checkpoint 的选择。

固定划分 40/10/5，batch=8，episodic_uniform，seed=0，学习率及 backbone 学习率 1e-5，
weight_decay=1e-4，梯度裁剪 1.0。动作和未来力均为 200ms。
正式配置最大 20,000 epoch，最低 3,000 epoch，patience=20 次验证，相对改善阈值 0.001，
每 250 次更新（50 epoch）验证；原动作/三维力/三维力矩多指标控制及分别保存最佳 checkpoint 的机制不变。

首轮仅测试模式运行 10 次更新，按现有 test 入口禁用早停，结束时执行完整验证及 checkpoint 回读。

## 入口与兼容性

新入口 `scripts/training/train_x14y08_wrench_roles.sh` 复用已有 Contact-prior 启动脚本。
默认是 `test`，默认历史区间 10ms；仅显式传入 `train` 才能正式训练。
默认结果位于独立的 `outputs/1mm_x14y08_55_wrench_roles_prior_h10ms_v1/`。

复验短训练（从本 worktree 执行；已有输出需要另设独立输出根目录）：

```bash
FORCEACT_OUTPUT_ROOT="$PWD/outputs/wrench_roles_recheck" \
  bash scripts/training/train_x14y08_wrench_roles.sh test 10
```

`--force-architecture roles` 接受 Contact/Motion + sensor wrench6。恢复 checkpoint 时可自动继承架构，
显式切换到 joint 会由原模型配置身份检查拒绝。旧模型仍默认为 joint。
新模型正式实验应重新初始化，不能把旧模型 checkpoint 视为新架构的完整续训状态。

## 验证记录

证据目录：`outputs/wrench_roles_verification_20261023/`。

- `config_audit.json`：与开发基点逐字节比较的原配置、loss、latent 和早停实现 SHA256，及实际短训练配置。
- `parameter_comparison.json`：基线 103,960,701 参数，新版 105,076,349 参数；增加 1,115,648（1.0731%）。
- `role_tests.log`：10 项角色专项测试，包含 CLI 架构继承及拒绝错误续训。
- 共 139 项不同测试通过：129 项旧路径回归 + 10 项角色专项测试。分两次运行：最初组合 138 项通过，补充 CLI 恢复测试后专项 10 项通过。
- `short_training.log`：真实数据完整网络短训练日志。

专项测试复现命令：

```bash
conda activate forceact
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=src python -m pytest -q tests/test_wrench_role_branches.py
```

关闭 pytest 插件自动加载用于隔离本机 ROS 插件的缺失依赖；没有安装或变更全局依赖。

最终短训练结果与资源用量已记入同目录的 `verification_summary.json`。

- 完整网络、batch=8，10 次更新（2 个完整采样 epoch）完成。
- prior_mean 和 zero 各验证 2,505 个固定窗口；三个角色的端点/区间指标及原指标均已生成。
- 每一步训练指标均为有限值；逐步核对角色损失加权等价，以及 β 始终为 10。
- checkpoint 保存/回读（模型、优化器、采样器）通过；各分支有效梯度由专项测试检查。
- 取样加训练平均 0.4169 秒/更新，完整双模式验证共 89.48 秒。
- 峰值张量显存 4,195,641,856 bytes（3.91 GiB）；峰值 PyTorch 预留显存 5,005,901,824 bytes（4.66 GiB）。
- 已保存 `monitor_snapshot.txt`，确认横向/轴向诊断能在现有监控脚本显示。
- 末步验证动作 MAE 0.060906 rad，仅为初始短训练结果。
短训练仅验证执行链路，不能用于判断收敛、任务成功率或优于原模型。

## Motion 扩展（2026-10-23）

Motion 使用相同三分支历史编码和预测头，架构标识 `act_aligned_motion_wrench_roles_v1`。
posterior 仅接收 qpos 和未来动作，未来力仅作为重建目标；验证使用零隐变量，无条件 prior 或 prior-match。
原 Motion 损失仍为动作 + 端点 + 0.5×区间 + 10×KL。
入口 `scripts/training/train_x14y08_wrench_roles_motion.sh [test|train] [10|50]`。

Motion 扩展及相关回归共 60 项通过（5.60 秒），涵盖两种历史、梯度、重载、原 Motion 路径以及 Contact/早停兼容性。
用户更新 4090 地址为 `192.168.8.112`。正式启动使用独立代码快照和结果目录；服务器产物限制在 `/home/stw/work/stw/`。
