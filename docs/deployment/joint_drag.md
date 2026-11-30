# 右臂关节拖动

在 4090 部署目录中运行：

```bash
conda activate tianji
cd /home/shutiao/tianji_deployment/ForceAwareACT
python scripts/deployment/run_joint_drag.py
```

程序默认读取 `configs/deployment/sessions/hole_to_peg_25points.json` 中的 SDK 路径、版本、SHA256、机器人 IP 和硬件许可。可用 `--config` 选择另一份共享部署配置。

启动后，程序独占 SDK 连接，检查右臂（SDK B）处于 IDLE，设置关节阻抗，确认静止后开启关节拖动。看到“右臂关节拖动已开启”后，按住末端按钮拖动，松开按钮暂停。与 SDK 示例一致，拖动过程受手动操作控制，SDK 的速度/加速度百分比不限制拖动速度。

关节刚度为 `[10, 10, 10, 1.6, 1, 1, 1]`，阻尼为 `[0.8, 0.8, 0.8, 0.4, 0.4, 0.4, 0.4]`，来自厂家 `showcase_new_control_sdk_usage.cpp::joint_drag()`。程序保留机器人当前工具参数。

退出时按 Ctrl+C。清理流程发送关闭拖动命令、核对拖动关闭反馈，再发送 IDLE 下使能，核对下使能反馈和持续 200ms 的低速状态，最后释放 SDK。即使关闭拖动失败，程序仍会尝试下使能，并明确报告未能确认的步骤。SIGTERM、终端 SIGHUP 及异常也进入相同清理流程。

请先正常退出其他 SDK 控制程序。该入口复用现有部署 SDK 占用锁和 UDP 端口检查。

预览和仅编译命令分别为：

```bash
python scripts/deployment/run_joint_drag.py --preview
python scripts/deployment/run_joint_drag.py --build-only
```

核心接口使用 SDK 自带头文件编译，缓存于仓库 `build/joint_drag_*.so`。构建指纹包含接口源码、SDK 库和头文件，SDK 的 SHA256 和版本还会在启动时核对。

离线测试：

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=src:. python -m pytest -q tests/test_joint_drag.py tests/test_return_to_start.py
```

实现参考厂家 `DEMO_PYTHON/showcase_joint_drag_arm_A.py`、`DEMO_C++/showcase_drag_joint.cpp` 和 `DEMO_C++/showcase_new_control_sdk_usage.cpp`。默认右臂 B 对应当前部署的机械臂。
