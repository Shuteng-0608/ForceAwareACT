# ACT 死区接入前版本对照分支

2026-10-30，经用户授权保存当前代码后，临时恢复死区接入前部署链路。未执行机器人运动、使能、下使能或参数下发。

## 恢复点

- 新 PC 完整代码/配置快照：`ac6602bbce4a834943db3d8e4a1df4d2363eac10`，分支 `codex/deployment-snapshot-20261030`。
- 本机完整工作区快照：`a3aad9c`，分支 `codex/workspace-snapshot-before-rollback-20261030`。
- 新 PC 临时测试分支：`codex/act-pre-deadband-20261030`。

快照包含各自主机当时受 Git 管理的代码、配置、测试和文档；两台主机原有差异分别保存。模型权重、数据、日志和 build 产物受既有 ignore 规则管理，保留在原路径，未纳入大文件提交。

## 回退范围

从 `build/deadband_before_20261030_084203_871718/` 恢复 7 个 Python 源文件及模型 registry：模型适配器、数据配置/采样/归一化、部署模型校验、正式运动入口和只读入口。

另从对应同步前备份恢复只读观察器、只读聚合器及其测试，撤回 300 Hz 只读采样/启动预热改动；从 checkpoint-selection 接入前备份恢复公共入口与配置加载器。累计恢复 13 个文件，与各自备份逐字节一致。

临时分支删除死区处理模块、相关死区/只读改动测试、6 个死区模型 manifest、24 个备选权重 manifest 及权重选择测试，共 35 个已保存于快照的文件。旧 ACT、非死区 Contact 和 50/100 Hz、聚合 CLI 选择仍可使用。死区别名及 action/force/moment 权重选择暂不可用。

保留当前公共参数和 x14y08 目标，以便与失败运行同条件比较：

- `act_chunk100`：同一 best.pt，SHA256 `dadd40a37fb8b8fd851670f3af60029453b691500cc2acf8055b6423b7e24a8b`。
- 推理/执行 100/100 Hz，recency，80 ms，action horizon 1000 ms。
- 刚度 `[12,12,12,10,9,9,9]`，阻尼 `[0.3,0.3,0.3,0.2,0.2,0.2,0.2]`。
- 速度 10%，加速度 30%；首动作误差 0.05 rad，后续误差 0.1 rad，单步 0.01 rad。
- 六维力保护保留；关节外力矩保护仍为用户此前设置的 false。

本次没有回退 SDK、控制传输库、标定、关节保护、相机输入处理或公共运行配置。83 个配置/执行器/二进制文件的指纹保持一致。这是按历史备份恢复的临时部署对照分支，未将整个训练仓库重置到某个日期。

## 验证

- 299 项推理、公共配置、ACT/Contact 兼容、动作执行保护及只读相关测试通过。
- 新 PC tianji/CUDA 实际加载 act_chunk100 权重，在 8 组历史真实双相机观测上运行；与死区前输出逐值一致，动作最大差 0 rad。
- 启动预览核对模型、关节保护、目标、相机输入、模型推理设置及会话全部一致；预览未连接设备。
- 没有以这次离线验证替代实际插入验证。

详细回退清单和核验结果位于 `build/pre_deadband_rollback_20261030/rollback_manifest.json`、`verification.json`、`pytest.txt` 和两份 `preview_*.json`。

## 人工测试

在新 PC 中，人工复位并确认静止、无接触后执行：

```bash
cd /home/shutiao/tianji_deployment/ForceAwareACT
conda activate tianji
export PYTHONPATH=src:.
git branch --show-current
python scripts/deployment/run_robot.py \
  --config configs/deployment/sessions/collection_stiffness.json \
  --model act_chunk100 \
  --goal-id x14y08 \
  --query-hz 100 \
  --aggregation recency \
  --decay-ms 80 \
  --enable-control \
  --operator-confirmed-no-contact \
  --seconds 30
```

显式频率/聚合参数与当前 JSON 相同，避免随后编辑公共配置导致对照条件变化。日志自动添加时间戳。

## 恢复当前快照

确保运行已结束、没有需要保存的新增代码/配置修改后，在新 PC 执行：

```bash
cd /home/shutiao/tianji_deployment/ForceAwareACT
git switch codex/deployment-snapshot-20261030
```

这只切换文件，不连接机械臂。若 Git 提示工作区修改冲突，先保存这些修改，不使用强制切换或 hard reset。
