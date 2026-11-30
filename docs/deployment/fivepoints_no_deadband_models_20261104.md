# 五点位无死区模型部署接入（2026-11-04）

部署电脑 `shutiao@192.168.8.112`，环境 `conda activate tianji`，仓库 `/home/shutiao/tianji_deployment/ForceAwareACT`。
本批模型库为 `/home/shutiao/ForceAwareACT_workspace/model_library/5points_x12_59_v3_20261104_no_deadband`，共 4 个 Contact-zero、4 个 Motion-CVAE；本次按模型库 action 索引接入 8 份 `best.pt`。

## 模型选择

命名约定：无死区模型不加后缀；以后有死区的变体标注 `_db`。旧 `_nodb` 名称保留兼容。

| 编号 | 模型 | 相机 | 历史／未来力 | `--model` 参数 |
| --- | --- | --- | --- | --- |
| 1 | Contact-zero | D455+D405 | 20×10 ms／20×10 ms | `contact_5points_dual_h20x10_f20x10_chunk100` |
| 2 | Contact-zero | D455+D405 | 4×50 ms／4×50 ms | `contact_5points_dual_h4x50_f4x50_chunk100` |
| 3 | Contact-zero | D455 | 20×10 ms／20×10 ms | `contact_5points_d455_h20x10_f20x10_chunk100` |
| 4 | Contact-zero | D455 | 4×50 ms／4×50 ms | `contact_5points_d455_h4x50_f4x50_chunk100` |
| 5 | Motion-CVAE | D455+D405 | 20×10 ms／20×10 ms | `motion_5points_dual_h20x10_f20x10_chunk100` |
| 6 | Motion-CVAE | D455+D405 | 4×50 ms／4×50 ms | `motion_5points_dual_h4x50_f4x50_chunk100` |
| 7 | Motion-CVAE | D455 | 20×10 ms／20×10 ms | `motion_5points_d455_h20x10_f20x10_chunk100` |
| 8 | Motion-CVAE | D455 | 4×50 ms／4×50 ms | `motion_5points_d455_h4x50_f4x50_chunk100` |

八个新模型名独立登记，原有 ACT 和 Contact 模型继续使用原路径。模型库归档的最佳 force/moment 指标可能来自不同训练时刻；本次接入的是最佳动作权重 `best.pt`，不把其他 checkpoint 的指标当作它的表现，也没有为本批登记其他权重选择。

## 输入和执行约定

- 59 条数据，训练/验证/测试为 40/10/9，训练孔位 x12y06、x12y08、x13y09、x14y08、x16y08。
- 全部为 100 步动作窗口，7 维绝对关节位置 rad，动作间隔 10 ms，完整窗口 1 秒；预测有效期继续按 action_horizon 为 1000 ms。
- 实时 RGB 相机顺序来自权重：双相机 `[d455,d405]`，单相机 `[d455]`。保留接收端 D405 旋转 180°、D455 不旋转的原处理。
- 力输入来自实时补偿、软件去皮后的六维传感器，顺序 `[Fx,Fy,Fz,Tx,Ty,Tz]`，单位 `[N,N,N,N*m,N*m,N*m]`，坐标系 `right_ft_measurement`。各权重使用自己的归一化与因果历史分块，保持原样本 mask。
- 本批无死区，输入/输出不额外置零。历史和未来力窗口均为 200 ms；4×50 ms 与 20×10 ms 分别遵循 checkpoint 元数据。
- Contact 使用 `contact_latent_mode=zero`；Motion 推理使用其模型的零动作隐变量路径。部署入口保存兼容的 zero 模式设置，不对 Motion 注入 Contact 隐变量。
- 100 Hz 执行保持原策略；`--query-hz` 支持 50 或 100 Hz，Motion 现已加入该入口的频率白名单。异步执行仍只使用已完成且有效的预测。支持配置 100 Hz 不代表已通过真实相机/机械臂联调的持续频率验收。
- 动作聚合方式和衰减仍可使用公共配置或 `--aggregation`、`--official-decay`、`--decay-ms` 覆盖。
- 原来五个统计目标和估算目标 x14y09、控制器刚度/阻尼、速度/加速度、位置/跳变限制、实际六维力保护和停止策略沿用现有配置。预测力只作诊断，不替代测量力保护。

## 操作示例

环境：

```bash
cd /home/shutiao/tianji_deployment/ForceAwareACT
conda activate tianji
export PYTHONPATH=src:.
```

先预览单 D455、4×50 ms 的 Contact 模型，不启动设备：

```bash
python scripts/deployment/run_robot.py \
  --config configs/deployment/sessions/collection_stiffness.json \
  --model contact_5points_d455_h4x50_f4x50_chunk100 \
  --goal-id x14y08 \
  --query-hz 50 \
  --seconds 3
```

实机测试由操作人员执行。使用当前开机后有效的标定参数，并在机械臂已复位、静止、无接触的状态启动：

```bash
python scripts/deployment/run_robot.py \
  --config configs/deployment/sessions/collection_stiffness.json \
  --model contact_5points_d455_h4x50_f4x50_chunk100 \
  --goal-id x14y08 \
  --query-hz 50 \
  --enable-control \
  --operator-confirmed-no-contact \
  --seconds 3
```

比较 Motion 时，将 model 换为表中对应名称；100 Hz 查询用 `--query-hz 100`。根据现场安装孔位修改 `--goal-id`，该参数只选择完成监测，不为模型提供目标条件或平移动作。日志目录自动生成，HUD 为 `http://127.0.0.1:8787`。

## 实现和验证

本次新增八份 manifest、模型登记项、集成测试和本说明；`ShadowConfig.validate_query_model()` 增加 Motion 的 100 Hz 许可，启动入口 help 随之更新。没有新增生产类或改变模型结构。新 PC 的补丁按现有源码生成，保留此前回退后的其他执行和观测逻辑。

八份真实 best.pt 在 tianji 环境重新计算 SHA256，与模型库 `BEST_ONLY_VERIFICATION.json` 一致；当前部署源码严格加载并通过 CUDA 合成观测推理。分别用当前部署源码和归档源码 `0c4215332d37b50311eeeeaf06685f8571b2525b` 对每份权重输入三组相同 RGB、关节位置和有效/缺失样本历史，所有输出逐元素一致，最大差 0。

张量形状：

| 项目 | 20×10 ms 模型 | 4×50 ms 模型 |
| --- | --- | --- |
| 动作输出 | `[100,7]` | `[100,7]` |
| 力端点输出 | `[20,6]` | `[4,6]` |
| 细粒度力输出 | `[20,3,6]` | `[4,15,6]` |

合成观测中 60 个原生历史时隙含 1 个无效样本，有效计数保持 59；未来力预测最后时隙为 anchor+200 ms，未来目标未作为模型输入。

本机相关测试 144 项通过。同步后在新 PC 重跑相同相关测试，并核验八个模型的默认入口以及 50/100 Hz 配置预览。全过程未连接机械臂或相机，未发送控制指令；实际闭环和持续推理频率待操作人员测试。

测试命令：

```bash
PYTHONPATH=src:. PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 OMP_NUM_THREADS=1 \
python -m pytest -q tests/test_no_deadband_five_point_deployment.py tests/test_query_timing.py \
  tests/test_deployment_config.py tests/test_five_point_act_deployment.py tests/test_contact_ah100_deployment.py
```

八模型校验与输出对照见 `build/fivepoints_no_deadband_deployment_20261104/exports/`、`parity.json`；同步、备份和入口核验见同目录的 `sync_result.json`、`cli_verification.json`。
