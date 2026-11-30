# 孔套 Peg：25 个点位独立部署配置

日期：2026-11-06。部署：`shutiao@192.168.8.112`，`/home/shutiao/tianji_deployment/ForceAwareACT`，Conda 环境 `tianji`。

## 文件与任务隔离

- 公共任务配置：`configs/deployment/sessions/hole_to_peg_25points.json`。本批所有模型共用。
- 独立目标目录：`configs/deployment/goals/hole_to_peg_25points50/`，含 x12–x16、y06–y10 全部 25 个目标。
- 模型契约目录为 `configs/deployment/models/hole_to_peg_25points50/`。原模型库对应 26 份 manifest，后续独立训练的权重在同一目录另行登记。
- 配置 `task_id` 和模型 `deployment_task_id` 均为 `hole_to_peg_25points50`。新模型配旧任务配置、旧模型配新任务配置均报错，防止同名点位混用。原有未标记任务的配置与模型继续兼容。
- `--goal-id` 只选择 FK 完成监测；模型的输入中没有点位编号，不会据此平移预测动作。

## 模型及权重

命名约定：无死区模型不加后缀；以后有死区的变体标注 `_db`。旧 `_nodb` 名称保留兼容。

模型参数使用 `htp` 简写；原 `_hole_to_peg_` 长名称仍兼容，指向同一权重及配置。

库：`/home/shutiao/ForceAwareACT_workspace/model_library/hole_to_peg_25points50_no_deadband_20261104`。共 4 Contact-zero、4 Motion-CVAE、2 ACT；全部 chunk100、100 Hz 动作、7 维绝对关节位置 rad，窗口 1 秒。

| 编号 | 模型参数 `--model` | 可选权重 |
|---|---|---|
| 1 | `contact_htp_dual_h20x10_f20x10_chunk100` | action / force / moment |
| 2 | `contact_htp_dual_h4x50_f4x50_chunk100` | action / force / moment |
| 3 | `contact_htp_d455_h20x10_f20x10_chunk100` | action / force / moment |
| 4 | `contact_htp_d455_h4x50_f4x50_chunk100` | action / force / moment |
| 5 | `motion_htp_dual_h20x10_f20x10_chunk100` | action / force / moment |
| 6 | `motion_htp_dual_h4x50_f4x50_chunk100` | action / force / moment |
| 7 | `motion_htp_d455_h20x10_f20x10_chunk100` | action / force / moment |
| 8 | `motion_htp_d455_h4x50_f4x50_chunk100` | action / force / moment |
| 9 | `act_htp_dual_chunk100` | action |
| 10 | `act_htp_d455_chunk100` | action |

2026-11-09 新增独立训练的双相机 ACT。使用 `--model act_htp_dual_chunk100_long` 选择第 66,000 步的最佳动作权重，路径为 `/home/shutiao/ForceAwareACT_workspace/training_runs/hole_to_peg_act_dual_long_seed0_no_deadband_20261107_v1/run/best.pt`。它使用同一 HTP 任务配置、25 个点位和零隐变量推理。原模型库第 9 组 `act_htp_dual_chunk100` 对应第 5,250 步。

2026-11-10 新增公平对照训练的四份动作权重，位于 `/home/shutiao/ForceAwareACT_workspace/model_library/hole_peg_dual_fair_20261109_v1/runs/`。ACT 名称为 `act_htp_dual_chunk100_fair_seed0` 和 `act_htp_dual_chunk100_fair_seed1`。Contact 名称为 `contact_htp_dual_h20x10_f20x10_chunk100_fair_seed0` 和 `contact_htp_dual_h20x10_f20x10_chunk100_fair_seed1`。四者使用双相机、chunk100、零隐变量，Contact 接入 20×10ms 六维力历史；均仅登记 `action`。

2026-11-11 新增同一公平对照实验的 seed2：`act_htp_dual_chunk100_fair_seed2` 对应 `runs/act_seed2/best.pt`（第 103,500 步）；`contact_htp_dual_h20x10_f20x10_chunk100_fair_seed2` 对应 `runs/contact_seed2/best.pt`（第 62,000 步）。两者沿用本 HTP 会话、25 个目标、双相机顺序 `[d455,d405]`、100 步动作和 zero 推理；Contact 历史及未来力均为 20×10ms。支持 `--query-hz 50/100`，执行仍为 100Hz；本次仅登记 `action`，各自从 checkpoint 加载归一化。仅新增模型条目及契约，机器人参数和保护配置保持现有值。

2026-11-13 新增同一实验的 seed3：`act_htp_dual_chunk100_fair_seed3` 对应 `runs/act_seed3/best.pt`（第 58,500 步）；`contact_htp_dual_h20x10_f20x10_chunk100_fair_seed3` 对应 `runs/contact_seed3/best.pt`（第 54,500 步）。模型库根目录仍为 `hole_peg_dual_fair_20261109_v1`；与 seed2 相同的双相机顺序、chunk100、zero 推理和 Contact 的 20×10ms 六维力历史/未来力。两者仅登记 `action`，按各自 checkpoint 加载归一化。`--query-hz 50/100` 均可配置，执行100Hz；此项只表示入口支持该频率，不表示完整实机链路已通过100Hz实时验收。本次不连接机器人，不改变 HTP 点位或现有控制/保护参数。

2026-11-23 新增同一实验的 seed4、seed5，均使用模型库 `hole_peg_dual_fair_20261109_v1/runs/` 下各自的 `best.pt`：

| `--model` | 权重目录 | 最佳动作权重步数 |
|---|---|---:|
| `act_htp_dual_chunk100_fair_seed4` | `act_seed4` | 79,000 |
| `contact_htp_dual_h20x10_f20x10_chunk100_fair_seed4` | `contact_seed4` | 61,000 |
| `act_htp_dual_chunk100_fair_seed5` | `act_seed5` | 56,500 |
| `contact_htp_dual_h20x10_f20x10_chunk100_fair_seed5` | `contact_seed5` | 65,500 |

四者沿用 HTP 公共会话、25 个目标、双相机 `[d455,d405]`、chunk100、zero 推理。Contact 使用 20×10ms 六维力历史和未来力，归一化从各自 checkpoint 读取。本次仅登记 `action`；`--query-hz 50/100` 可配置，执行仍为100Hz；频率选择不等于完整链路的实时稳定性验收。仅新增模型登记及契约，不修改任何机械臂或保护参数，不连接机器人。

`--checkpoint-selection action` 为默认 best.pt，force 对应 best_force.pt，moment 对应 best_moment.pt；每次加载该 checkpoint 的整套权重及自身归一化。Contact 用 zero，Motion/ACT 使用各自默认零动作隐变量路径。

无死区。六维力来源为实时重力补偿、固定偏置扣除及本次软件去皮后的传感器数据，顺序 Fx/Fy/Fz/Tx/Ty/Tz，单位 N/N·m，frame right_ft_measurement。历史与未来力各 200ms，分别为 20×10ms 或 4×50ms；原生样本 mask 保留。预测力不作为实测力保护输入。

推理频率可用 `--query-hz 50` 或 `100`；执行保持 100Hz。聚合沿用公共参数，支持 `--aggregation`、`--official-decay`、`--decay-ms`。模型与相机采样预处理由现有适配器执行。

## 目标生成与核验

用户确认 25 个编号表示 Peg 的不同安装位置，每点 2 条成功示教。仅用本任务 50 条新数据：原生实际关节角经现有右臂 FK 得到法兰位置；每条末尾 1 秒逐坐标中位数作为代表，再对同点两条代表等权取中位数。没有引用旧任务的目标中心或网格外推坐标。

半径 **4mm**，连续停留 **500ms**；时间间隔超过 20ms 会重置累计。对每条末尾 5 秒，以实际 GoalMonitor 检查，**50/50** 满足条件，最短连续在球内 **1859.76ms**。这是生成目标所用同批数据的描述性覆盖检查，不能当作独立验证集成功率或精确插入深度判据。每点仅两条示教，目标仍是粗略完成区域，verified=false。

25 个球心的最小间距 **21.47mm**，4mm 球彼此不重叠。仅作几何核对的网格拟合间距为 x方向 **24.93mm**、y方向 **24.81mm**，符合约25mm布局；拟合未用于替换实测球心。

![25 个目标区域](hole_to_peg_25points50_goals_20261106.png)

下表单位 mm，坐标系为 `marvin_m6_ccs40_right_base`，位置为法兰中心。

| goal-id | X | Y | Z |
|---|---:|---:|---:|
| x12y06 | 454.438 | -313.408 | 268.577 |
| x12y07 | 480.597 | -313.816 | 268.710 |
| x12y08 | 503.852 | -313.956 | 270.263 |
| x12y09 | 527.985 | -315.027 | 271.437 |
| x12y10 | 553.599 | -313.971 | 272.393 |
| x13y06 | 454.052 | -313.321 | 242.908 |
| x13y07 | 480.644 | -314.277 | 244.121 |
| x13y08 | 504.869 | -314.128 | 244.510 |
| x13y09 | 529.099 | -314.804 | 246.035 |
| x13y10 | 555.874 | -314.655 | 246.875 |
| x14y06 | 456.131 | -314.990 | 218.802 |
| x14y07 | 480.404 | -315.089 | 219.629 |
| x14y08 | 506.014 | -315.354 | 221.008 |
| x14y09 | 529.479 | -314.612 | 221.553 |
| x14y10 | 554.893 | -314.887 | 221.559 |
| x15y06 | 457.041 | -315.305 | 193.879 |
| x15y07 | 481.647 | -315.252 | 194.602 |
| x15y08 | 505.556 | -314.981 | 195.903 |
| x15y09 | 531.595 | -315.512 | 196.610 |
| x15y10 | 553.372 | -316.038 | 197.943 |
| x16y06 | 453.510 | -316.670 | 168.047 |
| x16y07 | 480.339 | -316.917 | 169.301 |
| x16y08 | 501.791 | -316.471 | 170.026 |
| x16y09 | 529.320 | -316.240 | 171.177 |
| x16y10 | 555.324 | -315.938 | 172.506 |

详细来源、MCAP SHA、每条末段离散程度、时间范围和覆盖结果：[目标统计 JSON](hole_to_peg_25points50_goals_20261106.json)。

## 当前可执行的配置预览

```bash
cd /home/shutiao/tianji_deployment/ForceAwareACT
conda activate tianji
export PYTHONPATH=src:.
python scripts/deployment/run_robot.py \
  --config configs/deployment/sessions/hole_to_peg_25points.json \
  --model act_htp_d455_chunk100 \
  --goal-id x14y08 \
  --query-hz 50 \
  --seconds 3
```

这是无设备预览。切换模型用上表别名，带力模型可加 `--checkpoint-selection force` 或 `moment`。当前没有执行实机校零、相机采集、运动或自动下使能。

## 运动参数的待确认事项

本轮按要求完成模型登记和新任务点位配置。新公共配置的机器人参数以 4090 当前设备配置为参考，未自动扩张关节范围或放宽力保护，`allow_hardware=false`。当前基线：刚度 [12,12,12,10,9,9,9]，阻尼 [0.3,0.3,0.3,0.2,0.2,0.2,0.2]，速度10%、加速度30%，首动作0.05rad、后续反馈0.1rad、单步0.01rad；六维力上限 [20,20,60]N，力矩 [1.15,2.55,0.24]N·m。关节外力估计阈值保护在此设备参考配置中为关闭状态，六维力保护保留。

新示教 15/50 条的实测关节及指令曾超出现有活动范围；13/50 条曾超过现有六维力阈值，主要是 Tx。应在正式运动前结合新任务再确定范围与阈值；本轮没有把数据峰值直接当作安全阈值。

## 2026-11-11：关节位置范围与采集桥接保持一致

按用户要求，HTP 公共会话的 `limits.joint_min_rad` / `joint_max_rad` 改为采集桥接的外层 backup guard，不再使用早期十孔示教的统计范围。来源：`tianji_io_teleop_bridge/include/tianji_io_teleop_bridge/joint_model.hpp` 的右臂七关节基础范围，以及 `config/bridge_both_test.yaml` 的 `teleop_soft_limits_enabled=false`、`teleop_joint_limit_extension_rad=0.02`、`joint_limit_tolerance_rad=0.0001`。目标接收检查每侧向外扩展 0.0201 rad；该模式不扣除 0.005 rad 的软限位余量。

| 关节 | 部署下限 rad | 部署上限 rad |
|---|---:|---:|
| J1 | -3.1268 | 1.5909 |
| J2 | -1.6961 | 0.0201 |
| J3 | -0.0201 | 3.1268 |
| J4 | -2.5508 | 0.1201 |
| J5 | -3.1268 | 3.1268 |
| J6 | -1.0673 | 1.0673 |
| J7 | -1.5909 | 1.5909 |

这些数值用于模型聚合后目标及实际反馈的位置保护，HTP 会话下所有模型共用，包括 fair seed0/1/2。控制器自身限位不被修改。此次仅调整这两个位置范围及其说明；刚度、速度/加速度、力保护、首动作/跟随误差、单步跳变、目标判定均保持各机器当前配置。其他任务会话和独立复位脚本不在本次修改范围。上节“15/50 条超出范围”是针对此前旧范围的历史审核结论。

## 代码与验证

配置解析器 `load_deployment_config()` 增加可选 task_id 匹配；未新增生产类或改变模型结构。新 PC 原有回退版本缺少 checkpoint-selection，本次恢复既有选择功能和日志标识，保留其余执行逻辑。

26 份真实权重已核对归档 CHECKSUMS.sha256，在 tianji 环境严格加载并完成 CUDA 合成观测推理；metadata 与对应 run_manifest 一致。动作 [100,7]，力端点 [20,6]/[4,6]，细粒度 [20,3,6]/[4,15,6]；无未来动作/力标签输入。

本机相关回归 254 项通过；新 PC tianji 环境 207 项通过。测试覆盖 26 权重、25 点位、50/100Hz解析、跨任务混用拒绝、默认不访问设备及目标连续停留。同步后 26 权重×50/100Hz 共 52 组实际入口预览通过；旧目标、旧会话文件和旧模型条目保留。

```bash
PYTHONPATH=src:. PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 OMP_NUM_THREADS=1 \
python -m pytest -q tests/test_hole_to_peg_deployment.py tests/test_deployment_config.py \
  tests/test_no_deadband_five_point_deployment.py tests/test_query_timing.py
```

处理记录：`build/hole_to_peg_deployment_20261106/`，包括 model_verification.json、entries.json、goal_monitor_replay.json、原始配置备份、测试日志及同步核验。目标统计脚本 derive_goals.py 和只读权重检查脚本 verify_models.py 位于同目录。
