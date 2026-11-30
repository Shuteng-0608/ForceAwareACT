# 实机部署权重选择（2026-10-30）

部署环境仍为新 PC 的 `tianji`，入口为 `scripts/deployment/run_robot.py`。

## 参数

| 参数 | 权重 | 含义 |
| --- | --- | --- |
| `--checkpoint-selection action` | `best.pt` | 默认；现有模型条目的动作最优权重 |
| `--checkpoint-selection force` | `best_force.pt` | 力误差最优时刻的整套权重 |
| `--checkpoint-selection moment` | `best_moment.pt` | 力矩误差最优时刻的整套权重 |

不传参数沿用原模型条目的权重路径。切换 force/moment 会同时切换动作预测、力预测等全部权重，并从所选 checkpoint 读取其自己的归一化参数；不会拼接不同训练时刻的预测头。

## 已登记范围

以下六种组合的普通 Contact 和 `contact_deadband_` 版本，均支持三种选择，共 12 个模型、24 份新增备选权重：

- `d455_h20x10_f20x10`
- `d455_h4x50_f20x10`
- `d455_h4x50_f4x50`
- `dual_h20x10_f20x10`
- `dual_h4x50_f20x10`
- `dual_h4x50_f4x50`

模型名为 `contact_<组合>_chunk100` 或 `contact_deadband_<组合>_chunk100`。
ACT 以及旧的 `--model contact` 目前只有默认动作权重；旧 contact 的目录中没有 best_force.pt/best_moment.pt。选择未登记的备选项会报错，不自动回退。

## 使用示例

以下命令仅预览配置，不连接机械臂、相机或启动 HUD：

```bash
cd /home/shutiao/tianji_deployment/ForceAwareACT
conda activate tianji
export PYTHONPATH=src:.
python scripts/deployment/run_robot.py \
  --config configs/deployment/sessions/collection_stiffness.json \
  --model contact_d455_h4x50_f4x50_chunk100 \
  --checkpoint-selection force \
  --goal-id x14y08 \
  --query-hz 100 \
  --seconds 3
```

实机指令由操作人员执行：在已有运动命令中增加 `--checkpoint-selection force` 或 `moment`；原来的 `--enable-control`、`--operator-confirmed-no-contact` 和会话硬件许可条件仍然适用。推理频率和聚合参数可照常另外传入，选权重不改变这些设置。

## 记录与维护

- `configs/deployment/models/registry.json` 的模型条目保留原来的 `checkpoint` 和 `manifest` 作为 action 默认值。可选 `checkpoints.force` / `checkpoints.moment` 分别登记 checkpoint 路径和对应 manifest。
- 备选 manifest 位于 `configs/deployment/models/checkpoint_selections/`，记录该权重的 SHA256、选择方式和训练 global_step。相机、力历史、力预测和动作长度必须与同一模型默认条目一致。
- 实际运行前沿用原来的文件 SHA256 检查、严格权重加载及数据契约检查；任意不匹配都会在连接机械臂前报错。
- `report.json` 内的 `deployment_configuration` 保存 `checkpoint_selection`、实际 `checkpoint` 路径、对应 manifest 及其哈希、可用选择、原始登记信息和本次覆盖项。
- force/moment 的自动日志目录带 `_force_` / `_moment_`。默认 action 的命名方式保持原状。
- 原始权重、机械臂公共配置、保护阈值及校准文件保持原状；新 PC 已有的额外 ACT 模型登记也予以保留。

## 实现与验证

修改 `run_robot.py` 和 `deployment_config.py`；新增 `_select_checkpoint()` 选择已登记的权重与 manifest 配对，没有新增生产模块或模型结构。

新 PC 在 tianji 环境对上述 24 份真实权重完成 SHA256 计算、严格加载和 CUDA 合成观测推理。动作输出保持 `[100,7]`；力端点输出为 `[20,6]` 或 `[4,6]`，细粒度输出为 `[20,3,6]` 或 `[4,15,6]`。这属于离线加载验证，未验证这些权重的实际闭环效果。

相关测试：

```bash
PYTHONPATH=src:. PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 OMP_NUM_THREADS=1 \
python -m pytest -q tests/test_checkpoint_selection.py tests/test_deployment_config.py \
  tests/test_contact_ah100_deployment.py tests/test_deadband_model_registry.py \
  tests/test_force_deadband_deployment.py tests/test_act_chunk_deployment.py \
  tests/test_d455_deployment.py tests/test_policy_input_recording.py
```

本机与新 PC 各通过 217 项相关测试。同步后，24 种模型/备选权重组合均通过部署入口的无设备预览核验，路径、SHA256、选择方式与实际加载验证结果一致。公共会话配置未改变，全程未连接机械臂或发送运动指令。

详细记录位于 `build/checkpoint_selection_20261030/`：`verification.json`（真实权重加载）、`cli_verification.json`（同步后入口核验）、`sync_result.json`（同步、备份与配置保留）。
