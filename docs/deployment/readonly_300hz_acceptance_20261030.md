# 300 Hz 只读采样修正与实时验收（2026-10-30）

## 结论

最终 **60 秒只读联调通过**：`passed=true`、`rate_passed=true`。新 PC 使用 Conda `tianji`，路径为 `/home/shutiao/tianji_deployment/ForceAwareACT`。

本轮测试模型为 `contact_deadband_d455_h4x50_f4x50_chunk100`：单 D455、六维力、Contact-zero、chunk100、历史 4×50 ms、未来力 4×50 ms。D405 设备可被识别，但本模型不使用它，测试没有启动 D405 图像流。

全程使用无电机接口的只读传输库，仅连接反馈并选择传感器遥测通道 216。没有发送目标、运动、使能、下使能或运动参数指令。结束后 SDK 正常释放，未遗留测试进程。

## 问题与修正

原只读观察器每次读完再睡 2 ms，实测约 437.67 Hz；采集桥接配置 `publish_rate_hz=300.0`，checkpoint 的 `torque_rate_hz=300`。过快的只读输入在 50 ms 内达到 23～24 帧，超过训练配置的 20 帧容量，首轮推理前被拒绝。

现在复用现有 `QuerySchedule`，按单调时钟的固定 300 Hz 节拍读取最新反馈。错过的采样时刻跳过，不补读，不伪造样本。仍保留每次实际接收时间、同帧传感器与关节角、同帧重力补偿和因果可用时间。

模型历史容量、分块、阈值和归一化均未放宽或重算。正式运动入口的反馈轮询原本即为约 300 Hz；本轮只修改只读路径，未修改运动执行器。

采样修复后的测试还暴露了首轮启动额外耗时。最终启动顺序为：

1. 加载模型并完成既有合成观测预热。
2. 启动相机、只读反馈与 HUD，静止无接触时软件去皮并积累历史。
3. 初始化影子聚合子进程，使用不含动作的握手消息完成队列准备。
4. 用真实观测预热模型路径，记录耗时；预热预测不提交给聚合器。
5. 等到下一个推理时钟边界，再开始完整 60 秒计时与严格验收。

各次未通过的记录均保留；验收标准没有排除首条计时预测或放宽超时限制。

## 最终实测

| 项目 | 结果 |
| --- | --- |
| 计时运行长度 | 60.020 s |
| 推理设定／实测 | 50 Hz／49.99996 Hz |
| 预测次数 | 3001 |
| 观测跳过／过期 IPC | 0／0 |
| 预测超时／推理调度丢槽 | 0／0 |
| 模型推理 P50／P99／最大 | 6.024／6.737／8.639 ms |
| 观测锚点到发布 P99／最大 | 9.542／13.052 ms |
| 首条计时预测锚点到发布 | 7.896 ms |
| 原生反馈实测频率 | 300.00435 Hz |
| 反馈间隔 P99／最大 | 3.352／4.722 ms |
| 任意 50 ms 内最多原生样本 | 16，容量仍为 20 |
| 各预测的 200 ms 有效力历史样本数 | 60～60 |
| D455 间隔 P99／最大 | 34.314／35.764 ms |
| 图像最大年龄／状态最大年龄 | 33.982／2.322 ms |
| 100 Hz 影子聚合提案 | 6002 |
| 聚合断档／丢执行槽 | 0／0 |
| HUD 帧数／丢渲染槽 | 7028／0 |
| HUD HTTP 画面核对 | HTTP 200，JPEG，状态 valid=true |
| SDK 正常释放 | True |
| 错误 | [] |

这里只验收了该模型在静止条件下的 50 Hz 实时观测、推理、HUD 与影子聚合；没有测试机械臂动作或插入效果，也没有进行 100 Hz 推理验收。

## 软件去皮与死区核对

去皮使用当前标定文件与现有静止判据，窗口 5.002 s，共 1502 帧。

通道顺序为 `[Fx, Fy, Fz, Tx, Ty, Tz]`，单位为 `[N, N, N, N·m, N·m, N·m]`。去皮后测量均值为：

```text
[0.00138098, 0.00165519, -0.00478479, -4.81053e-06, -2.04344e-05, -8.32967e-05]
```

模型按 checkpoint 自动使用阈值 `[0.06, 0.05, 0.05, 0.002, 0.003, 0.0009]`。首个历史窗口的 60 帧六轴值均处在死区内，模型分支置零；原始补偿、去皮后的值继续供 HUD 显示。已逐值核对死区公式，时间戳与有效 mask 保持不变，源值为 float64，打包为 float32。

模型力历史形状仍为 `[1,4,20,6]`，动作输出 `[100,7]` rad，未来端点力 `[4,6]`，未来细粒度力 `[4,15,6]`。物理零仍为有效测量；模型预测的力不做二次硬置零。

## 改动文件与验证

| 文件 | 改动 |
| --- | --- |
| `scripts/deployment/observe_sensor_ft_readonly.py` | 新增 `feedback_poll_schedule()`、`--poll-hz`，默认 300；固定节拍读取与采样报告 |
| `scripts/deployment/shadow_sensor_readonly.py` | 新增 `observer_command()`、`warm_live_observation()`、`first_query_boundary()`；从 checkpoint 传入读取频率，计时前预热、记录分段耗时 |
| `src/force_aware_act/control/readonly_aggregation.py` | 现有类启动时完成无动作 IPC 握手；不产生模型查询或动作提案 |
| `tests/test_sensor_readonly_polling.py` | 新增采样率、迟到跳槽、实际时间戳、同帧与只读行为、真实观测预热测试 |
| `tests/test_readonly_aggregation.py` | 验证握手不会变成动作或预测 |

未新增生产类或模块，复用现有调度器；公共会话、目标、安全保护、SDK、补偿库及运动入口未修改。同步后核对 27 个受保护文件指纹一致，五个目标源码／测试文件在两台电脑上完全一致。

- 相关采样、死区、补偿、调度与聚合测试：本机 **92 passed**（8.66 s），新 PC **92 passed**（7.39 s）。
- 最终预热顺序和分段记录调整后，受影响测试定向复核：两端各 **25 passed**（0.34 s）。

定向复核命令：

```bash
PYTHONPATH=src:. PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 OMP_NUM_THREADS=1 python -m pytest -q \
  tests/test_sensor_readonly_polling.py tests/test_shadow_sensor_readonly.py \
  tests/test_readonly_aggregation.py
```

## 测试历史

下表目录均位于新 PC `/home/shutiao/tianji_deployment/ForceAwareACT/reports/`：

| 目录 | 预测次数 | 预测超时 | 严格验收 passed |
| --- | --- | --- | --- |
| deadband_d455_h4x50_f4x50_readonly_50hz_60s_20261030_122301_c0a82a | 0 | 0 | False |
| deadband_d455_readonly_poll300_query50_60s_20261030_123324_2250d4 | 3000 | 1 | False |
| deadband_d455_readonly_poll300_warm_query50_60s_20261030_123610_8f63b1 | 3000 | 1 | False |
| deadband_d455_readonly_poll300_ipcprimed_query50_60s_20261030_124403_3db788 | 3000 | 1 | False |
| deadband_d455_readonly_final_poll300_query50_60s_20261030_124554_7871e0 | 3001 | 0 | True |

三轮中间版本均完成完整 60 秒数据链路运行，但因首条计时预测超时未通过严格节拍标准；最终版本通过。预热与 IPC 握手的独立指标均保留在各报告中，没有改写历史报告。

## 记录位置

最终新 PC 报告目录：

```text
/home/shutiao/tianji_deployment/ForceAwareACT/reports/deadband_d455_readonly_final_poll300_query50_60s_20261030_124554_7871e0
```

本地汇总：`outputs/deployment_wrench_deadband_live_20261030/`，包括初次失败报告、各阶段报告、最终 `final_report.json`、`final_analysis.json`、`final_hud_http_audit.json` 与 `test_results.json`。

最终模型：

```text
/home/shutiao/ForceAwareACT_workspace/model_archive/contact_zero_deadband_20261030/d455_h4x50_f4x50/best.pt
```

SHA256：`66d53391ecbf888b188cc8cb7b4dcf44f8815ad1e39700c4f8dda22c65f562db`。

源码同步与修改前备份在两台电脑对应仓库的 `build/readonly_polling_20261030/` 下，包含 `before/`、`startup/`、`ipc/`、`final/` 分阶段记录。未提交或推送 Git；原有工作区修改保留。
