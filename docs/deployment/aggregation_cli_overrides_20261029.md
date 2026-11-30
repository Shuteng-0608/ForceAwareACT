# 动作聚合参数的命令行覆盖

2026-10-29 已在现有 `run_robot.py` 入口补齐并同步到新 PC。部署目录为 `/home/shutiao/tianji_deployment/ForceAwareACT`，使用 Conda 环境 `tianji`。本次没有修改 SDK、传输库、模型权重、公共配置文件或动作保护条件，不需要重新构建 C++ 库。

## 1. 参数

| 参数 | 可选值／约束 | 含义 |
|---|---|---|
| `--aggregation` | `official`／`recency`／`newest` | 选择本次聚合方式 |
| `--official-decay` | 有限数值，可正、零、负 | 仅 `official` 使用的序号衰减系数 |
| `--decay-ms` | 有限正数，单位 ms | 仅 `recency` 使用的时间衰减常数 |
| `--query-hz` | `50`／`100` | 保留现有推理频率选择；动作执行始终 100 Hz |

**优先级：本次明确传入的参数 > 公共 JSON 配置。**未传入的字段继续沿用配置文件。程序不回写 JSON，也不会因改变推理频率自动修改衰减系数。

这套参数对使用统一入口的所有已登记模型生效，模型选择不改变机器人阻抗与保护参数。

## 2. 各聚合方式

每个执行时刻仅考虑已经完成、未过期且覆盖当前执行时刻的预测；融合的是这些预测对**同一个执行时刻**给出的动作目标。

### official

候选按观测时间从旧到新排序，权重为：

```text
w_i ∝ exp(-official_decay × i)，i 从 0 开始
```

- 正数：偏重旧预测。
- 零：对所有有效候选等权平均。
- 负数：偏重新预测；这是现有聚合器已经支持的行为，此次只开放命令行传入。
- 同一个数值在 50／100 Hz 下不代表相同的时间权重分布；例如 100 Hz、0.05 的时间权重约对应 50 Hz、0.1。

用法：

```bash
--aggregation official --official-decay 0.05
```

### recency

权重为 `exp(-age_ms / decay_ms)`，再归一化。值越小，越偏重新预测；值越大，更多旧预测参与。`decay_ms` 是时间常数，不是预测硬截止时间，预测有效期仍由公共配置和模型 action chunk 决定。

```bash
--aggregation recency --decay-ms 80
```

### newest

仅采用最新、已完成并覆盖当前执行时刻的有效预测，不做多轮平均。它仍可能来自已有预测窗口中的后续动作，并不保证每个执行步都有一次新完成的推理。

```bash
--aggregation newest
```

`official_decay` 在 recency／newest 模式下不参与权重；`decay_ms` 在 official／newest 模式下不参与权重。只传入衰减系数不会自动切换聚合方式，请同时明确传入 `--aggregation`。

## 3. 完整命令

先进入部署目录与环境：

```bash
cd /home/shutiao/tianji_deployment/ForceAwareACT
conda activate tianji
export PYTHONPATH=src:.
```

### 不连接硬件的配置预览

```bash
python scripts/deployment/run_robot.py \
  --config configs/deployment/sessions/collection_stiffness.json \
  --model contact_d455_h4x50_f4x50_chunk100 \
  --goal-id x14y08 \
  --query-hz 100 \
  --aggregation official \
  --official-decay 0.05 \
  --seconds 60
```

没有 `--enable-control` 时，仅解析、输出配置，不连接机器人、相机或启动 HUD。

### 由操作者执行的实机命令

机械臂复位、静止、无接触且无外力后，操作者执行：

```bash
python scripts/deployment/run_robot.py \
  --config configs/deployment/sessions/collection_stiffness.json \
  --model contact_d455_h4x50_f4x50_chunk100 \
  --goal-id x14y08 \
  --query-hz 100 \
  --aggregation official \
  --official-decay 0.05 \
  --enable-control \
  --operator-confirmed-no-contact \
  --seconds 60
```

可将聚合相关行替换为上述 recency／newest 参数；其他运行参数不必变动。图像、SDK、模型和传感器接入继续使用既有配置。运行目录自动生成时间戳，HUD 为 `http://127.0.0.1:8787`。

## 4. 运行记录与验证

预览及运行日志中的：

- `deployment_configuration.configuration`：原始公共配置内容。
- `deployment_configuration.overrides`：本次明确传入的推理频率／聚合覆盖值。
- `deployment_configuration.execution`：实际解析后的完整执行配置。
- `controller.goal_selection.config`：控制进程实际使用的执行配置。

覆盖参数在进入硬件执行入口前完成验证；非法聚合方式、非有限系数、非正 `decay_ms` 会被拒绝。所有现有硬件许可、六维力保护、目标监测和停止流程保持原样。

本次修改：

- `scripts/deployment/run_robot.py`：新增三个 argparse 参数并传给配置解析器。
- `src/force_aware_act/control/deployment_config.py`：扩展 `load_deployment_config()`，验证覆盖值，保留原始文件快照并记录实际覆盖值。
- `tests/test_deployment_config.py`：增加覆盖优先级、原配置不变、非法值拒绝、禁用预览和模拟实机分派验证。

未新增生产模块或类，模型动作／力输入输出张量形状不变，推理和聚合算法本身未改动。

验证：本机 145 项、新 PC `tianji` 环境 123 项相关测试通过；新 PC 实际入口完成 official／recency／newest 与负系数的禁用预览，均显示 `hardware_connected=false`、`commands_sent=false`。同步前后全部公共 session 文件哈希一致，包括操作者已经修改为 0.05 的 `collection_stiffness.json`。

本机测试：

```bash
PYTHONPATH=src:. PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 OMP_NUM_THREADS=1 \
  /home/stw/miniconda3/envs/forceact/bin/python -m pytest -q \
  tests/test_deployment_config.py tests/test_official_negative_decay.py \
  tests/test_official_decay_presets.py tests/test_contact_ah100_deployment.py \
  tests/test_query_timing.py tests/test_act_chunk_deployment.py tests/test_d455_deployment.py
```

新 PC 测试使用 `tianji` 的 Python，运行上述公共配置、Contact 接入、时序、chunk 和单相机相关五个测试文件，共 123 项；均使用禁用预览或被替换的硬件分派函数，没有打开 SDK 连接。

同步前备份：

```text
/home/shutiao/tianji_deployment/ForceAwareACT/build/aggregation_cli_before_20261029_104322_717884
```

核验记录：[cli_verification.json](../../outputs/contact_zero_decay005_review_20261029/cli_verification.json)。
