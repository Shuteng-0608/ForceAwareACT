#!/usr/bin/env python3
"""Right-arm point move to the task start, with SDK speed/acceleration at 3%."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import json
import math
from pathlib import Path
import signal
import socket
import sys
import time
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[2]
# Prefer this checkout even when the conda environment has an older installation.
sys.path.insert(0, str(ROOT / "src"))
TARGET_DEG = (-110.0, -90.0, 90.0, -110.0, 0.0, 0.0, 0.0)
TARGET_RAD = tuple(math.radians(value) for value in TARGET_DEG)
RATIO_PERCENT = 3
# Shared task bounds already include 0.05 rad around the historical demo extrema.
# Add another 0.05 rad for this reset only, giving a total 0.10 rad margin.
EXTRA_JOINT_MARGIN_RAD = 0.05
TOLERANCE_DEG = 0.1
DWELL_S = 0.5
STATIONARY_RAD_S = 0.01


def seven(values, name, *, positive=False):
    if (not isinstance(values, (list, tuple)) or len(values) != 7
            or any(isinstance(v, bool) or not isinstance(v, (int, float))
                   or not math.isfinite(v) or (positive and v <= 0) for v in values)):
        raise ValueError(f"{name} requires seven finite {'positive ' if positive else ''}numbers")
    return tuple(values)


def load_settings(path):
    """Read only robot/gains/joint bounds; no policy, camera or config writes."""
    path = Path(path).resolve()
    config = json.loads(path.read_text())
    if config.get("schema_version") != "robot_deployment_session_v1":
        raise ValueError("unsupported deployment configuration")
    session, robot, controller = config["session"], config["robot"], config["controller"]
    if type(session.get("allow_hardware")) is not bool:
        raise ValueError("allow_hardware must be a JSON boolean")
    lower = seven(config["limits"]["joint_min_rad"], "joint_min_rad")
    upper = seven(config["limits"]["joint_max_rad"], "joint_max_rad")
    if any(not lo < hi for lo, hi in zip(lower, upper)):
        raise ValueError("configured joint lower limits must be below upper limits")
    lower = tuple(round(value - EXTRA_JOINT_MARGIN_RAD, 8) for value in lower)
    upper = tuple(round(value + EXTRA_JOINT_MARGIN_RAD, 8) for value in upper)
    if any(not lo <= q <= hi for lo, hi, q in zip(lower, upper, TARGET_RAD)):
        raise ValueError("initial task pose is outside the configured joint limits")
    return {
        "config": str(path), "robot_ip": robot["ip"], "allow_hardware": session["allow_hardware"],
        "sdk": str((path.parent / robot["sdk"]).expanduser().resolve()),
        "transport": str((path.parent / robot["transport"]).expanduser().resolve()),
        "baseline": {
            "velocity_ratio_percent": RATIO_PERCENT,
            "acceleration_ratio_percent": RATIO_PERCENT,
            "joint_stiffness_nm_per_degree": seven(controller["right_joint_stiffness"], "K", positive=True),
            "joint_damping_ratio": seven(controller["right_joint_damping"], "D", positive=True),
        },
        "joint_min_rad": lower, "joint_max_rad": upper,
        "extra_joint_margin_rad": EXTRA_JOINT_MARGIN_RAD,
        "expected_sdk_version": session["expected_sdk_version"],
        "expected_sdk_sha256": session["expected_sdk_sha256"],
    }


@contextmanager
def sdk_owner(sdk):
    """Same ownership lock as policy deployment; also detect the vendor UI."""
    with (Path(sdk).parent / ".right_arm_control.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("另一个部署程序正在使用 SDK，请先正常退出它。") from exc
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            try:
                probe.bind(("0.0.0.0", 4730))
            except OSError as exc:
                raise RuntimeError("SDK 的 UDP 4730 端口被占用，请先正常退出 ui_EN.py 或其他控制程序。") from exc
        yield


class PointMove:
    """One final SDK target, then measured arrival; never a policy rollout."""

    def __init__(self, transport, settings, *, clock=time, emit=print):
        self.transport, self.settings, self.clock, self.emit = transport, settings, clock, emit
        self.last_frame = self.last = self.tool_context = None
        self.last_new_at = clock.monotonic()
        self.mode_attempted = False

    def feedback(self, *, stopping=False):
        row = self.transport.read()
        now = self.clock.monotonic()
        frame = row["frame_serial"]
        if self.last_frame == frame:
            if now - self.last_new_at > 0.1:
                raise RuntimeError("SDK feedback stopped advancing for 100 ms")
            return None
        if self.last_frame is not None:
            if now - self.last_new_at > 0.1:
                raise RuntimeError("SDK feedback gap exceeded 100 ms")
            if frame < self.last_frame and not (self.last_frame > 900000 and frame < 100000):
                raise RuntimeError("SDK feedback sequence reset")
        self.last_frame, self.last_new_at, self.last = frame, now, row
        q = seven(row["qpos_rad"], "measured joint position")
        seven(row["qvel_rad_s"], "measured joint velocity")
        if not stopping:
            if row["error_code"] != 0:
                raise RuntimeError(f"controller error: {row['error_code']}")
            if any(not lo <= value <= hi for value, lo, hi in zip(
                    q, self.settings["joint_min_rad"], self.settings["joint_max_rad"])):
                raise RuntimeError("measured position is outside the configured task joint limits")
            context = (tuple(row["tool_kine"]), tuple(row["tool_dyn"]))
            if self.tool_context is not None and context != self.tool_context:
                raise RuntimeError("tool configuration changed during the point move")
            self.tool_context = context
        return row

    def wait(self, predicate, timeout_s, label, *, check=None, stopping=False):
        end = self.clock.monotonic() + timeout_s
        while self.clock.monotonic() < end:
            row = self.feedback(stopping=stopping)
            if row is not None:
                if check:
                    check(row)
                if predicate(row):
                    return row
            self.clock.sleep(0.005)
        raise RuntimeError(f"timeout: {label}")

    def submit(self, callback, label, *, stopping=False, check=None):
        end = self.clock.monotonic() + 0.1
        while self.clock.monotonic() < end:
            # A failed feedback channel must not prevent the best-effort IDLE
            # packet. Its physical effect is checked separately afterwards.
            if not stopping:
                row = self.feedback()
                if check:
                    check(row if row is not None else self.last)
            result = callback()
            if result == "submitted":
                return
            if result != "busy":
                raise RuntimeError(f"SDK {label}: {result}; {getattr(self.transport, 'last_submission_detail', None)}")
            self.clock.sleep(0.005)
        raise RuntimeError(f"SDK remained busy: {label}")

    def parameters_match(self, row):
        baseline = self.settings["baseline"]
        return (row["velocity_ratio_percent"] == RATIO_PERCENT
                and row["acceleration_ratio_percent"] == RATIO_PERCENT
                and all(abs(a - b) <= 1e-4 for a, b in zip(
                    seven(row["joint_stiffness_nm_per_degree"], "feedback K"), baseline["joint_stiffness_nm_per_degree"]))
                and all(abs(a - b) <= 1e-5 for a, b in zip(
                    seven(row["joint_damping_ratio"], "feedback D"), baseline["joint_damping_ratio"])))

    @staticmethod
    def idle(row):
        if row["state"] != 0:
            raise RuntimeError("机械臂不是 IDLE 状态，请先正常结束当前控制。")

    def motion_checks(self, row):
        if row["state"] != 3 or row["impedance_type"] != 1:
            raise RuntimeError("right joint impedance mode was lost")
        if not self.parameters_match(row):
            raise RuntimeError(f"{RATIO_PERCENT}% speed/acceleration or impedance readback changed")

    def stationary(self, *, near_target=False):
        start, rows = None, []

        def observed(row):
            nonlocal start, rows
            now = self.clock.monotonic()
            slow = max(map(abs, row["qvel_rad_s"])) <= STATIONARY_RAD_S
            near = self.error_deg(row) <= TOLERANCE_DEG
            if not slow or (near_target and not near):
                start, rows = None, []
                return False
            rows.append(tuple(row["qpos_rad"]))
            if any(max(joint) - min(joint) > 0.005 for joint in zip(*rows)):
                start, rows = now, [rows[-1]]
            if start is None:
                start = now
            return now - start >= DWELL_S
        return observed

    @staticmethod
    def error_deg(row):
        return max(abs(math.degrees(q) - target) for q, target in zip(row["qpos_rad"], TARGET_DEG))

    def servo_off(self):
        self.transport.revoke_targets()
        self.submit(self.transport.servo_off, "servo off", stopping=True)
        stable = self.stationary()

        def idle_and_still(row):
            nonlocal stable
            if row["state"] != 0:
                # Reset the stable window until IDLE is actually reported.
                stable = self.stationary()
                return False
            return stable(row)
        return self.wait(idle_and_still, 3.0, "IDLE and standstill confirmation", stopping=True)

    def run(self, timeout_s=30.0):
        """Own the connection; stop and release it on completion/Ctrl+C/error."""
        completed = False
        try:
            self.transport.open(self.settings["robot_ip"])
            row = self.wait(self.stationary(), 3.0, "initial standstill", check=self.idle)
            self.emit("当前关节角(°): " + ", ".join(f"{math.degrees(q):.3f}" for q in row["qpos_rad"]))
            self.emit("目标关节角(°): " + ", ".join(f"{q:.1f}" for q in TARGET_DEG))
            self.submit(lambda: self.transport.configure(self.settings["baseline"]),
                        f"{RATIO_PERCENT}% parameters", check=self.idle)
            settled_at = self.clock.monotonic() + 0.25
            self.wait(lambda r: self.clock.monotonic() >= settled_at and self.parameters_match(r),
                      2.0, f"{RATIO_PERCENT}% parameter readback", check=self.idle)
            self.mode_attempted = True
            self.submit(self.transport.enter_impedance, "joint impedance")
            settled_at = self.clock.monotonic() + 0.25
            self.wait(lambda r: self.clock.monotonic() >= settled_at and r["state"] == 3
                      and r["impedance_type"] == 1 and self.parameters_match(r),
                      2.0, "joint impedance readback")
            self.submit(lambda: self.transport.target(TARGET_RAD,
                        deadline_ns=int((self.last_new_at + 0.02) * 1e9)),
                        "initial pose target", check=self.motion_checks)
            self.emit(f"已确认速度 {RATIO_PERCENT}%、加速度 {RATIO_PERCENT}%，正在返回初始任务点位……")
            stable, next_print = self.stationary(near_target=True), self.clock.monotonic() + 1

            def arrived(row):
                nonlocal next_print
                if self.clock.monotonic() >= next_print:
                    self.emit(f"最大关节误差: {self.error_deg(row):.3f}°")
                    next_print = self.clock.monotonic() + 1
                return stable(row)
            self.wait(arrived, timeout_s, "initial pose arrival", check=self.motion_checks)
            row = self.servo_off()
            if row["error_code"] != 0:
                raise RuntimeError(f"controller error after servo off: {row['error_code']}")
            if self.error_deg(row) > TOLERANCE_DEG:
                raise RuntimeError("position moved outside 0.1 degrees after servo off")
            completed = True
            result = {"final_qpos_deg": [math.degrees(q) for q in row["qpos_rad"]],
                      "max_joint_error_deg": self.error_deg(row), "servo_off_confirmed": True}
            self.emit("已到达初始任务点位并确认静止、下使能。")
            self.emit(json.dumps(result, ensure_ascii=False))
            return result
        finally:
            try:
                if not completed and self.mode_attempted:
                    try:
                        self.servo_off()
                        self.emit("返回中断：已确认下使能并静止。")
                    except Exception as exc:
                        self.emit(f"停止状态未能确认，请检查机械臂：{exc}")
            finally:
                self.transport.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/deployment/sessions/collection_stiffness.json")
    parser.add_argument("--timeout", type=float, default=30.0, help="arrival timeout in seconds (default: 30)")
    parser.add_argument("--preview", action="store_true", help="print the plan without loading or connecting SDK")
    args = parser.parse_args(argv)
    try:
        if not math.isfinite(args.timeout) or not 0 < args.timeout <= 180:
            raise ValueError("timeout must be in (0, 180] seconds")
        settings = load_settings(args.config)
        if args.preview:
            print(json.dumps(dict(settings, arm="right", target_deg=TARGET_DEG,
                  tolerance_deg=TOLERANCE_DEG, timeout_s=args.timeout, hardware_connected=False,
                  commands_sent=False), ensure_ascii=False, indent=2))
            return 0
        if not settings["allow_hardware"]:
            raise ValueError("configuration disables hardware control")
        with sdk_owner(settings["sdk"]):
            from force_aware_act.control.sdk_transport import RightArmTransport
            # A point move needs joint feedback, not camera/policy/FT-tare setup.
            options = SimpleNamespace(allow_hardware=True, ft_calibration_file=None,
                expected_sdk_version=settings["expected_sdk_version"],
                expected_sdk_sha256=settings["expected_sdk_sha256"])
            transport = RightArmTransport(settings["transport"], settings["sdk"], options, enable_control=True)
            PointMove(transport, settings).run(args.timeout)
        return 0
    except KeyboardInterrupt:
        print("已收到中断。", file=sys.stderr)
        return 130
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        print(f"返回初始点失败：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    def interrupted(_signum, _frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupted)
    raise SystemExit(main())
