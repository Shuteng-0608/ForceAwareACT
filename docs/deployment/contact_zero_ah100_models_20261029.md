# 2026-10-29：chunk100 ACT／Contact-zero 模型部署接入

## 1. 交付与核验范围

7 组最佳动作权重已接入新 PC 的现有部署入口。部署路径为 `/home/shutiao/tianji_deployment/ForceAwareACT`，使用 Conda 环境 **`tianji`**。

模型库：`/home/shutiao/ForceAwareACT_workspace/model_library/1mm_x14y08_55_v3_20261029_ah100`。

- 1 号 ACT 与昨天成功部署的 D455 单相机权重 SHA256 相同，保留入口 `act_d455_chunk100`。
- 新增六个明确区分相机、历史及未来力分块的 Contact 别名；原有 `act`、`contact`、`act_chunk100` 等登记保持原样。
- 所有组部署动作策略均选择 `best.pt`。本次未将 `best_force.pt` 或 `best_moment.pt` 登记为动作策略。
- ACT 和本批 Contact 均支持 **50 Hz／100 Hz 推理选择**；动作执行和动作采样间隔仍为 **100 Hz／10 ms**。
- 复用归档源码 `9db72bf4cc75deacbd99275274bbf20578d9e737` 中的独立力分块、容量、力头采样逻辑，接入现有部署代码。运行时使用部署工作目录中的适配器和现有实时传感器读取链路。
- 未修改模型库权重、标定参数、SDK 文件或公共 session 的数值参数。本轮没有连接机器人、操作相机或进行软件去皮。

## 2. 模型选择表

下列编号只属于本次 `20261029_ah100` 模型库。所有动作输出均为 `[100,7]`，单位 rad，覆盖未来约 1 秒。

| 本库编号 | `--model` 参数 | 图像 | 力历史 | 未来力端点 |
|---|---|---|---|---|
| 1 | `act_d455_chunk100` | D455 | — | — |
| 2 | `contact_dual_h20x10_f20x10_chunk100` | D455、D405 | 20×10 ms | 20×10 ms |
| 3 | `contact_dual_h4x50_f20x10_chunk100` | D455、D405 | 4×50 ms | 20×10 ms |
| 4 | `contact_d455_h20x10_f20x10_chunk100` | D455 | 20×10 ms | 20×10 ms |
| 5 | `contact_d455_h4x50_f20x10_chunk100` | D455 | 4×50 ms | 20×10 ms |
| 6 | `contact_dual_h4x50_f4x50_chunk100` | D455、D405 | 4×50 ms | 4×50 ms |
| 7 | `contact_d455_h4x50_f4x50_chunk100` | D455 | 4×50 ms | 4×50 ms |

所有 Contact 使用原六维力联合编码架构和 **contact-zero** 推理，登记参数为 `contact_latent_mode="zero"`、`deterministic_prior=true`。模型自己的相机顺序、数据配置、归一化、架构和权重指纹均随模型选择；机械臂阻抗、动作保护、SDK 与目标设置仍来自同一个公共 session。

## 3. 力输入、分块和预测输出

### 3.1 实时读取

同帧 SDK 反馈中的实际关节角与原始六维力，经现有补偿库实时扣除工具重力、重力矩及固定标定偏置；任务开始前静止无接触时捕获本次去皮偏置。有效数据进入模型缓冲区、实际受力保护、HUD 和日志。

模型输入保持训练坐标系 `right_ft_measurement`，通道顺序 `[Fx,Fy,Fz,Tx,Ty,Tz]`，单位 `[N,N,N,N·m,N·m,N·m]`。本次接入未重新实现独立标定程序；启动时继续加载最新标定文件：

```text
/home/shutiao/tianji_ws/src/tianji_io_teleop_bridge/config/right_ft_calibration_current.yaml
```

### 3.2 历史分块

两种历史窗口长度均为 200 ms，按 `(left,right]` 分组保留实际可用原生样本和缺失 mask。

| 历史 | 名义每块样本数（300 Hz） | 每块预留容量 | 模型输入形状 |
|---|---:|---:|---|
| 20×10 ms | 3 | 8 | `[1,20,8,6]` |
| 4×50 ms | 15 | 20 | `[1,4,20,6]` |

容量与实际样本数不同。缺失样本保留 mask；发生容量溢出时明确报错，不截断后继续，也不把未来样本放入历史窗口。

### 3.3 未来力输出

| 未来配置 | 端点输出 | 适配器细粒度输出 | 端点相对预测锚点 |
|---|---|---|---|
| 20×10 ms | `[20,6]` | `[20,3,6]` | 10、20、…、200 ms |
| 4×50 ms | `[4,6]` | `[4,15,6]` | 50、100、150、200 ms |

两种细粒度输出均为 **60 个名义 300 Hz 时隙**，总窗口 200 ms。适配器仅输出有监督的名义时隙，剔除模型内部预留的填充位置，并使用对应 checkpoint 的归一化参数反归一化。

未来力分块不会将动作窗口改为 200 ms，也不会改变 10 ms 动作间隔。4×50 ms 的两个力头按训练实现读取 decoder 索引 `[0,5,10,15]`。

预测结果新增记录到 `predictions.jsonl` 的 `predicted_force` 字段，包含 `pred_force`、`pred_force_highrate` 及适配器提供的时间戳。预测力仅作诊断记录；执行目标仍只取 `pred_action`，保护仍使用实时测得的补偿／去皮后六维力。

预测力时间戳沿用模型观测时钟；动作 metadata 与原始 SDK 日志使用主机 monotonic 时钟。需要跨日志对齐时，按运行报告中的 `clock_offset_ns` 换算，避免直接混用两种时间戳。

## 4. 推理频率选择

统一入口新增显式覆盖参数：

```text
--query-hz 50
--query-hz 100
```

- 不传该参数时，读取公共 `execution.query_hz`；新 PC 当前为 100。
- 命令行覆盖只对本次运行生效，不回写公共 JSON。
- `run_config.json`、运行报告及解析快照记录本次实际频率和覆盖值。
- 执行器固定 100 Hz，动作窗口仍为 100 步／1 秒。
- 推理超过周期时跳过已错过的调度槽，不补发过去动作，不压缩动作时间轴；设置 100 Hz 不等于保证每个执行步都有新预测。

当前公共聚合模式为 **`official`，`official_decay=0.1`**。该系数按候选排序索引计算权重，改变推理频率也会改变候选数量和加权预测年龄。因此比较模型时应保持同一频率，并单独记录频率对照结果。

## 5. 当前公共控制与保护参数

以下来自新 PC 的实际解析快照。本次只更新频率说明注释，保留数值与开关原值。

```yaml
right_joint_stiffness: [12.0, 12.0, 12.0, 10.0, 9.0, 9.0, 9.0]
right_joint_damping: [0.3, 0.3, 0.3, 0.2, 0.2, 0.2, 0.2]
velocity_ratio_percent: 10
acceleration_ratio_percent: 30
aggregation: official
official_decay: 0.1
max_prediction_age_ms: action_horizon  # 本批解析为1000ms
first_action_error_rad: 0.05          # 七关节分别适用
following_error_rad: 0.10             # 七关节分别适用
max_command_step_rad: 0.01            # 七关节分别适用
joint_external_torque_protection_enabled: false
ft_force_hard_n: [20.0, 20.0, 60.0]
ft_torque_hard_nm: [1.15, 2.55, 0.24]
```

刚度单位为 N·m/度，阻尼为阻尼比。关节外力矩保护本次保持关闭；六维力硬保护、关节位置范围、动作误差与跳变、数据超时保护保持现有配置。正常结束仍按静止确认后下使能，保护故障仍按既有立即下使能流程处理。

x14y08 法兰目标中心为 `[508.424017,-314.891371,226.706469]` mm，目标球半径 **4 mm**，连续占据要求 **500 ms**。`--goal-id` 选择完成监测目标，不作为模型条件输入。

## 6. 已完成的离线核验

- 本机相关测试：**330 项通过**。
- 新 PC `tianji` 相关测试：**303 项通过**。可编辑公共配置的默认值假设在本机模板上检查，新 PC 检查其实际参数及相关功能测试。
- 7 个 `best.pt`：重新校验 SHA256、严格加载权重、检查归一化、相机数量和数据契约。
- 在独立进程中使用归档源码和部署源码，对同一组合成图像、实际关节格式和含缺失 mask 的因果力历史进行推理。全部动作、力与时间戳输出的**最大数值差为 0**。
- 7 组分别测试 50／100 Hz，每档每组 **2 秒**；各完成 100／200 次预测，调度槽丢失和发布超期均为 0。
- 默认入口与两档频率的预览均无硬件连接，测试中阻止了实机调度函数。
- SDK／传输库文件指纹匹配，当前标定文件可由现有补偿数学库加载；没有连接 SDK 或采集去皮样本。

### RTX 4090 合成耗时

“预处理＋推理 P99”为每组 80 次独立测量；最后一列为 100 Hz 调度阶段的耗时 P99，两组统计的运行条件与样本不同。

| 编号 | 预处理＋推理 P99 / ms | 50 Hz：完成数／超期数 | 100 Hz：完成数／超期数 | 100 Hz 工作耗时 P99 / ms |
|---|---:|---:|---:|---:|
| 1 | 4.319 | 100／0 | 200／0 | 4.877 |
| 2 | 10.521 | 100／0 | 200／0 | 9.251 |
| 3 | 8.808 | 100／0 | 200／0 | 8.979 |
| 4 | 6.573 | 100／0 | 200／0 | 7.325 |
| 5 | 6.069 | 100／0 | 200／0 | 7.075 |
| 6 | 8.746 | 100／0 | 200／0 | 8.989 |
| 7 | 6.004 | 100／0 | 200／0 | 8.819 |

这些测试使用合成观测，不包含真实 USB 采集、HUD、SDK 反馈、控制进程通信和实际运动，不能直接视为完整实机链路的持续频率验收。双相机 Contact 的 100 Hz 余量较小，实际运行应核查 `missed_query_slots`、`prediction_deadline_misses`、图像年龄及停止原因。

## 7. 新 PC 操作指令

由操作人员执行。任务前确认静止、末端无接触且无人施加外力，使启动流程能够软件去皮。

### 7.1 环境

```bash
cd /home/shutiao/tianji_deployment/ForceAwareACT
conda activate tianji
export PYTHONPATH=src:.
```

### 7.2 不连接设备的预览

以下例子选择本库 7 号、100 Hz，省略 `--enable-control`：

```bash
python /home/shutiao/tianji_deployment/ForceAwareACT/scripts/deployment/run_robot.py \
  --config /home/shutiao/tianji_deployment/ForceAwareACT/configs/deployment/sessions/collection_stiffness.json \
  --model contact_d455_h4x50_f4x50_chunk100 \
  --goal-id x14y08 \
  --query-hz 100 \
  --seconds 3
```

预览不读取实时图像、不启动 HUD、不连接机器人。

### 7.3 3 秒实机测试

```bash
python /home/shutiao/tianji_deployment/ForceAwareACT/scripts/deployment/run_robot.py \
  --config /home/shutiao/tianji_deployment/ForceAwareACT/configs/deployment/sessions/collection_stiffness.json \
  --model contact_d455_h4x50_f4x50_chunk100 \
  --goal-id x14y08 \
  --query-hz 100 \
  --enable-control \
  --operator-confirmed-no-contact \
  --seconds 3
```

选择 50 Hz 时将 `--query-hz 100` 改为 `--query-hz 50`。切换模型时只更换表中 `--model` 的值，首次换权重仍建议先用 3 秒。日志目录自动带时间戳，HUD 为 `http://127.0.0.1:8787`。本次交付没有自动执行这些实机命令。

## 8. 权重与证据

### 01：`act_d455_chunk100`

```text
/home/shutiao/ForceAwareACT_workspace/model_library/1mm_x14y08_55_v3_20261029_ah100/models/01_act_d455_ah100/best.pt
SHA256: 4aceb8013b52a8cdc0c9e51485fcaf61f54b0ba8e3f131f1f19a392f88193d75
```

### 02：`contact_dual_h20x10_f20x10_chunk100`

```text
/home/shutiao/ForceAwareACT_workspace/model_library/1mm_x14y08_55_v3_20261029_ah100/models/02_contact_zero_dual_h20x10_f20x10_ah100/best.pt
SHA256: acefc59954baf90fd7521f34f50e34c64dbe65aeccb30569df9ad3b82097d7de
```

### 03：`contact_dual_h4x50_f20x10_chunk100`

```text
/home/shutiao/ForceAwareACT_workspace/model_library/1mm_x14y08_55_v3_20261029_ah100/models/03_contact_zero_dual_h4x50_f20x10_ah100/best.pt
SHA256: be3fbc5fe0af35b10e547383ab13d5a2458157c08142a2079a8ecb93995ea5b7
```

### 04：`contact_d455_h20x10_f20x10_chunk100`

```text
/home/shutiao/ForceAwareACT_workspace/model_library/1mm_x14y08_55_v3_20261029_ah100/models/04_contact_zero_d455_h20x10_f20x10_ah100/best.pt
SHA256: ff04ca77602047ce849172ad6b0f70b7ae452f1c94f38fc3c4eaea06d07c210c
```

### 05：`contact_d455_h4x50_f20x10_chunk100`

```text
/home/shutiao/ForceAwareACT_workspace/model_library/1mm_x14y08_55_v3_20261029_ah100/models/05_contact_zero_d455_h4x50_f20x10_ah100/best.pt
SHA256: a9b4ee6be7db002a57d7f6a67438423aa795a630f01abbd4fae79fefe312bbbf
```

### 06：`contact_dual_h4x50_f4x50_chunk100`

```text
/home/shutiao/ForceAwareACT_workspace/model_library/1mm_x14y08_55_v3_20261029_ah100/models/06_contact_zero_dual_h4x50_f4x50_ah100/best.pt
SHA256: 630d3959171a6902bd6eee1bb19c40411307ef6f0d11e300954edf6affc458e9
```

### 07：`contact_d455_h4x50_f4x50_chunk100`

```text
/home/shutiao/ForceAwareACT_workspace/model_library/1mm_x14y08_55_v3_20261029_ah100/models/07_contact_zero_d455_h4x50_f4x50_ah100/best.pt
SHA256: 53568ad7057048ef7204b9eeb4dfd8baad9433dd0ec20b95fc0bcde0700b4926
```


1 号的公共入口继续指向原训练目录 `best.pt`，上表模型库中的副本具有相同 SHA256，本次两份来源均已核对。

### 接入文件

- [公共模型登记](/home/stw/ForceAwareACT_workspace/ForceAwareACT/configs/deployment/models/registry.json)。
- [统一运行入口](/home/stw/ForceAwareACT_workspace/ForceAwareACT/scripts/deployment/run_robot.py)。
- [部署配置解析](/home/stw/ForceAwareACT_workspace/ForceAwareACT/src/force_aware_act/control/deployment_config.py)。
- [因果观测与推理适配器](/home/stw/ForceAwareACT_workspace/ForceAwareACT/src/force_aware_act/inference/real_robot.py)。
- [专项测试](/home/stw/ForceAwareACT_workspace/ForceAwareACT/tests/test_contact_ah100_deployment.py)。

### 核验记录

- [交付汇总](/home/stw/ForceAwareACT_workspace/ForceAwareACT/outputs/contact_zero_ah100_deployment_20261029/verification.json)。
- [真实权重加载与耗时](/home/stw/ForceAwareACT_workspace/ForceAwareACT/outputs/contact_zero_ah100_deployment_20261029/model_verification.json)。
- [归档源码数值对照](/home/stw/ForceAwareACT_workspace/ForceAwareACT/outputs/contact_zero_ah100_deployment_20261029/reference_parity.json)。
- [14 份模型／频率解析快照](/home/stw/ForceAwareACT_workspace/ForceAwareACT/outputs/contact_zero_ah100_deployment_20261029/resolved_configs.json)。
- [文件与补偿库加载检查](/home/stw/ForceAwareACT_workspace/ForceAwareACT/outputs/contact_zero_ah100_deployment_20261029/preflight.json)。

新 PC 原始核验目录：`/home/shutiao/tianji_deployment/ForceAwareACT/reports/contact_ah100_deployment_20261029_v1`。

更新前备份：`/home/shutiao/tianji_deployment/ForceAwareACT/build/contact_ah100_before_20261029_095435_492249`。

### 修改范围与测试

数据配置／分块增加独立历史与未来力周期；模型配置、共享编码器和力头按已训练的周期／容量读取；适配器保留原有同帧传感器入口并正确裁除未来力填充槽。新增 `force_prediction_record()` 仅序列化预测力日志。`load_deployment_config()` 新增可选 `query_hz` 覆盖，`run_robot.py` 暴露同名命令行参数，旧模型登记和旧配置默认行为保留。

专项测试命令（本机）：

```bash
cd /home/stw/ForceAwareACT_workspace/ForceAwareACT
PYTHONPATH=src:. PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 OMP_NUM_THREADS=1 \
  /home/stw/miniconda3/envs/forceact/bin/python -m pytest -q \
  /home/stw/ForceAwareACT_workspace/ForceAwareACT/tests/test_contact_ah100_deployment.py
```
