# 可配置的双向力死区

分支：`codex/wrench-deadband`；基础提交：`9db72bf`（已有独立历史/未来力分块）。
本次完成实现、背景统计、回归测试和有限步功能测试，未启动正式训练。

## 处理定义

每个通道在物理单位下独立执行：

```python
y_i = 0 if abs(x_i) <= threshold_i else x_i
```

正负对称，包含边界。超过阈值的值完整保留，不减去阈值，不去均值，不平滑、不裁剪峰值。
例如 Fx 阈值 0.06 N：-0.05 和 +0.05 都归零，-0.07 和 +0.07 都保持原值。

处理发生在归一化和模型 float32 转换之前，作用于：

- 历史力输入，包括零值样本参与的 mean/max/last 编码；
- Contact posterior 的未来力输入；
- endpoint 和区间未来力标签；
- 仅使用训练集原生样本拟合的均值、标准差。

训练集读取与 `RealRobotPolicyAdapter` 的历史准备共用同一采样函数，推理使用
checkpoint 中保存的阈值。无需增加未来观测，采样锚点、时间戳、有效性 mask 不变。
物理值归零后仍是有效观测；归一化后的数值不一定为零。真实缺失样本依旧被 mask。

这是标签预处理：模型输出仍为连续的预测值，并没有在输出端再次强制归零。
启用后的力 MAE 对应处理后的目标；和原始目标上的旧 MAE 不是完全相同的评价对象，
后续对照仍应比较同一验证样本的动作误差，并另行评估原始物理力误差。

## 配置方法

新增可选字段 `RealRobotDataConfig.force_deadband_thresholds`，默认 `None`，即关闭。
省略该字段时原配置序列化、checkpoint contract 和数值行为保持兼容。
阈值必须是长度等于所选力维度的有限非负向量；单通道设为 0 可保留其非零读数。

六维候选配置：`configs/real_robot/right_arm_wrench6_deadband.json`，仅在原六维
20×10 ms 配置基础上新增：

```json
{
  "force_deadband_thresholds": [0.06, 0.05, 0.05, 0.002, 0.003, 0.0009]
}
```

顺序固定为 Fx/Fy/Fz/Tx/Ty/Tz，单位为 N/N/N/N·m/N·m/N·m。
三维传感器输入使用三项；原有七维关节力输入使用七项 N·m；换算后的三维力使用三项 N。
配置和函数按对应维度校验，不把 N 与 N·m 组成一个共同范数。

训练入口新增命令行覆盖，已有启动脚本末尾可以传入：

```bash
--force-deadband-thresholds 0.06 0.05 0.05 0.002 0.003 0.0009
```

因此可以保留既有单/双相机、20×10 ms / 4×50 ms 历史及未来力分块配置，只覆盖死区参数。
阈值没有写死在模型中；网络形状、池化、损失权重、采样、早停机制没有改动。
旧启动脚本默认仍关闭。采用本候选时须指定上述参数或新的配置文件。

阈值和 `symmetric_physical_deadband_v1` 处理定义自动进入 run manifest 和 checkpoint。
训练入口重新计算处理后的训练集归一化，不复用旧统计。
恢复训练必须提供相同数据配置/阈值；变更阈值会被现有严格身份检查拒绝，
应为不同阈值选择独立实验目录，从头训练。

## 原 55 条单点数据的前 3 秒

数据：`/home/stw/Downloads/1mm-x14y08_hdf5_raw_v3`。
保持已有 40/10/5 划分；全部55条共49,422组六维样本。
窗口以每条记录最早已保存数据流的 log_ns 为起点，使用 [0,3) 秒原生传感器值。
本次没有对数据集去均值、滤波、修改或写回。

低速筛选：当前可用状态中全部关节 abs(qvel)<0.01 rad/s，状态年龄<=20 ms。
它是背景诊断条件，不是经过人工确认的静止/无接触标签。
仅40条训练记录参与阈值拟合，其中33条具有低速样本，共6,248组。
按绝对值P99向上取整：力步长0.01 N，Tx/Ty步长0.0005 N·m，Tz步长0.0001 N·m。
测试/验证记录只报告覆盖率，不用于调节阈值。

| 通道 | 训练集低速绝对值P99 | 候选死区 ± | 全55条低速样本覆盖率 |
| --- | ---: | ---: | ---: |
| Fx / N | 0.058051 | 0.06 | 99.20% |
| Fy / N | 0.042477 | 0.05 | 99.55% |
| Fz / N | 0.044924 | 0.05 | 99.48% |
| Tx / N·m | 0.001729 | 0.002 | 99.27% |
| Ty / N·m | 0.002501 | 0.003 | 99.31% |
| Tz / N·m | 0.000897 | 0.0009 | 99.04% |

全55条的低速统计共47条记录、9,262组样本。完整前三秒含运动，
各轴实际会被归零的比例为83.31%、91.22%、93.27%、84.97%、79.74%、98.85%。
统计文件分别保留正值、负值归零数量，两个方向都参与统计和处理。
这些是较小的候选阈值，不能据此证明自由空间动作更稳定；训练效果需后续对照。

复现：

```bash
conda activate forceact
python scripts/analyze_wrench_background.py \
  --data-root /home/stw/Downloads/1mm-x14y08_hdf5_raw_v3 \
  --split configs/datasets/1mm_x14y08_55_wrench6_v1/split.json \
  --output-dir outputs/wrench_deadband_55_first3s_new
```

本次产物在 `outputs/wrench_deadband_55_first3s/`：
`statistics.json` 保存逐条与各split统计、源身份及正负归零数量；
`first3s.png` 为未滤波真实曲线，绿色带为候选双向死区。
`normalization_deadband.json` 保存40条训练记录的处理后统计。

## 实现与验证

- `force_preprocessing.py::apply_force_deadband`：任意批维度、末维为力通道的numpy数组，
  无状态、非原地处理，输出形状/数据类型不变。
- `sampling.py::_read_force`：历史与未来标签使用同一处理；归一化统计调用同一函数。
- `train_real_robot.py`：CLI覆盖；`prepare_wrench6_training.py`：同时记录原始与处理后的分布。
- `analyze_wrench_background.py`：训练集限定阈值统计。

回归命令：

```bash
PYTHONPATH=src PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest \
  tests/test_force_deadband.py tests/test_real_robot_wrench6.py \
  tests/test_real_robot_sensor_force3.py tests/test_real_robot_data.py \
  tests/test_real_robot_inference.py tests/test_real_robot_history50ms.py \
  tests/test_future_force_50ms.py tests/test_real_robot_training.py \
  tests/test_prepare_wrench6_training.py tests/test_wrench_role_branches.py -q
```

结果：149 passed（其中19项新增测试）；覆盖正负/边界/零阈值、非法参数、
缺失mask、无未来信息、原始文件不变、离线在线一致、Contact/Motion梯度、
checkpoint恢复与阈值变更拒绝、默认关闭兼容。

真实数据另完成四组有限步测试：Contact/Motion × 历史20×10 ms / 4×50 ms，
完整网络、双相机、640×480、batch=8、action chunk100、未来力20×10 ms，
各2次更新，使用缓存的预训练视觉骨干。训练归一化来自40条训练记录；
每组额外验证4个固定的留出样本，不能当作完整验证集性能评估。
全部loss、梯度和验证指标有限；离线和推理历史张量逐元素一致；
动作输出[100,7]有限，GPU峰值分配约4.2～4.3 GiB。
2步的loss数值不用于判断模型效果。测试未保存可部署模型或启动正式训练。

有限步测试脚本及详细结果：
`outputs/wrench_deadband_55_first3s/real_checks.py`、
`real_checks.json`、`real_checks.log`；单测日志为 `pytest.log`。
