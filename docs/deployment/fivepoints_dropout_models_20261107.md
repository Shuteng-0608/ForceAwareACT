# 五点位 dropout 消融模型部署（2026-11-07）

新 PC：`shutiao@192.168.8.112`，部署仓库 `/home/shutiao/tianji_deployment/ForceAwareACT`，环境 `conda activate tianji`。
模型库 `/home/shutiao/ForceAwareACT_workspace/model_library/5points_x12_59_v3_20261105_dropout`。

共 20 组权重：训练 dropout=0 与 0.01 各 10 组，每组 2 个 ACT、4 个 Contact-zero、4 个 Motion-CVAE。均为原五点位 59 条数据，训练/验证/测试 40/10/9。训练孔位 x12y06、x12y08、x13y09、x14y08、x16y08。

## 模型注册名

| 库编号 | 训练 dropout | `--model` |
|---|---|---|
| 1 | 0 | `act_5points_dual_chunk100_dropout0p00` |
| 2 | 0 | `act_5points_d455_chunk100_dropout0p00` |
| 3 | 0 | `contact_5points_dual_h20x10_f20x10_chunk100_dropout0p00` |
| 4 | 0 | `contact_5points_dual_h4x50_f4x50_chunk100_dropout0p00` |
| 5 | 0 | `contact_5points_d455_h20x10_f20x10_chunk100_dropout0p00` |
| 6 | 0 | `contact_5points_d455_h4x50_f4x50_chunk100_dropout0p00` |
| 7 | 0 | `motion_5points_dual_h20x10_f20x10_chunk100_dropout0p00` |
| 8 | 0 | `motion_5points_dual_h4x50_f4x50_chunk100_dropout0p00` |
| 9 | 0 | `motion_5points_d455_h20x10_f20x10_chunk100_dropout0p00` |
| 10 | 0 | `motion_5points_d455_h4x50_f4x50_chunk100_dropout0p00` |
| 11 | 0.01 | `act_5points_dual_chunk100_dropout0p01` |
| 12 | 0.01 | `act_5points_d455_chunk100_dropout0p01` |
| 13 | 0.01 | `contact_5points_dual_h20x10_f20x10_chunk100_dropout0p01` |
| 14 | 0.01 | `contact_5points_dual_h4x50_f4x50_chunk100_dropout0p01` |
| 15 | 0.01 | `contact_5points_d455_h20x10_f20x10_chunk100_dropout0p01` |
| 16 | 0.01 | `contact_5points_d455_h4x50_f4x50_chunk100_dropout0p01` |
| 17 | 0.01 | `motion_5points_dual_h20x10_f20x10_chunk100_dropout0p01` |
| 18 | 0.01 | `motion_5points_dual_h4x50_f4x50_chunk100_dropout0p01` |
| 19 | 0.01 | `motion_5points_d455_h20x10_f20x10_chunk100_dropout0p01` |
| 20 | 0.01 | `motion_5points_d455_h4x50_f4x50_chunk100_dropout0p01` |

## 配置约定

- 新名称独立注册；已有模型名和权重不变。每个模型使用自身 checkpoint 保存的架构、归一化、相机顺序和数据契约。
- dropout 是训练时参数。部署适配器使用 `eval()`，不做 MC-dropout，推理时不随机丢弃神经元。Contact-zero 用零接触隐变量；ACT/Motion 使用原零动作隐变量推理路径。
- ACT 只输入指定 RGB 和 7 维实际关节角；传感器力仍用于保护和 HUD，不输入 ACT。
- Contact/Motion 使用六维实时重力补偿及任务软件去皮后的传感器历史，`right_ft_measurement`，顺序 Fx/Fy/Fz/Tx/Ty/Tz，单位 N/N/N/N*m/N*m/N*m，无死区。历史与未来力均 200 ms，20×10 ms 或 4×50 ms 各按模型契约打包。
- 动作为 `[100,7]` 绝对关节角 rad，间隔 10 ms，共 1 秒。推理可传 `--query-hz 50` 或 `--query-hz 100`；执行仍为 100 Hz，预测有效期由公共 `action_horizon` 配置确定。聚合、孔位、机械臂刚度/阻尼、速度/加速度和保护配置继续由公共 session 控制。
- 本模型库只传输了 `best.pt`，故仅支持默认 action。训练记录里的最佳力/力矩指标可能来自其他训练时刻，未归档的 best_force/best_moment 不登记、不回退。
- `--goal-id` 仅选择完成监测，不为模型提供孔位条件或平移动作。

## 预览命令（不连接硬件）

```bash
cd /home/shutiao/tianji_deployment/ForceAwareACT
conda activate tianji
export PYTHONPATH=src:.
python scripts/deployment/run_robot.py \
  --config configs/deployment/sessions/collection_stiffness.json \
  --model contact_5points_d455_h4x50_f4x50_chunk100_dropout0p01 \
  --goal-id x14y08 --query-hz 50 --seconds 3
```

换训练 dropout=0，将后缀改成 `_dropout0p00`。需要其他模型，使用上表完整名称。实机操作由操作人员执行，本次接入未运行真实观测或机械臂闭环。

## 验证

新 PC 的 tianji 环境使用当前部署源码逐一重新核对全部 20 份 best.pt 的 SHA256、权重与训练配置一致性、严格权重加载和 CUDA 合成观测推理。检查全部模块处于 eval 状态，相同观测重复输出逐元素一致；权重保持原样。

输出：ACT `[100,7]`；带力模型另有端点 `[20,6]` 或 `[4,6]`，细粒度力 `[20,3,6]` 或 `[4,15,6]`。合成输入只包含当前/历史观测，60 个原生力历史样本中 1 个无效，保留 mask 后有效数 59；未来动作和未来力不作模型输入。

证据：`build/fivepoints_dropout_deployment_20261107/verification.json`、`sync_report.json`。新增生产内容为 20 份 manifest 和注册项；没有新增生产类、函数或修改推理/执行代码。配置集成测试覆盖两组模型、50/100 Hz、相机/历史/模型映射、公共控制配置不随模型改变、无硬件预览及缺失 checkpoint 明确报错。

```bash
PYTHONPATH=src:. PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 OMP_NUM_THREADS=1 python -m pytest -q tests/test_dropout_five_point_deployment.py tests/test_deployment_config.py tests/test_no_deadband_five_point_deployment.py
```
