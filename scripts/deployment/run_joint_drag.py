#!/usr/bin/env python3
"""Right joint drag. Hold the end button to drag; Ctrl+C exits and disables."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import ctypes
import hashlib
import ipaddress
import json
import math
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from scripts.deployment.return_to_start import sdk_owner

# Vendor showcase_new_control_sdk_usage.cpp::joint_drag(), applied to arm B.
STIFFNESS = (10., 10., 10., 1.6, 1., 1., 1.)
DAMPING = (.8, .8, .8, .4, .4, .4, .4)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def settings(path):
    path = Path(path).resolve()
    data = json.loads(path.read_text())
    if data.get("schema_version") != "robot_deployment_session_v1":
        raise ValueError("unsupported deployment configuration")
    sdk = (path.parent / data["robot"]["sdk"]).resolve()
    address = str(ipaddress.IPv4Address(data["robot"]["ip"]))
    return dict(config=str(path), sdk=str(sdk), robot_ip=address,
                expected_sdk_sha256=data["session"]["expected_sdk_sha256"],
                expected_sdk_version=data["session"]["expected_sdk_version"],
                allow_hardware=data["session"]["allow_hardware"])


def build(config):
    sdk = Path(config["sdk"])
    if digest(sdk) != config["expected_sdk_sha256"]:
        raise ValueError("SDK differs from the configured deployment library")
    source = Path(__file__).with_name("joint_drag_transport.cpp")
    fingerprint = hashlib.sha256(source.read_bytes() + sdk.read_bytes())
    for header in sorted(sdk.parent.glob("*.h")):
        fingerprint.update(header.read_bytes())
    output = ROOT / "build" / f"joint_drag_{fingerprint.hexdigest()[:16]}.so"
    if not output.exists():
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix(".building")
        subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
                        "-shared", "-fPIC", "-I", str(sdk.parent), str(source), str(sdk),
                        "-Wl,-z,defs", "-o", str(temporary)], check=True)
        temporary.replace(output)
    return output


class Transport:
    def __init__(self, path, expected_version):
        self.library = ctypes.CDLL(str(path))
        for name in ("jd_open", "jd_read", "jd_configure", "jd_enter_mode",
                     "jd_drag", "jd_idle", "jd_close"):
            getattr(self.library, name).restype = ctypes.c_int
        pointer = ctypes.POINTER(ctypes.c_double)
        self.library.jd_open.argtypes = [ctypes.c_int] * 4
        self.library.jd_read.argtypes = [pointer, ctypes.c_int]
        self.library.jd_configure.argtypes = [pointer, pointer]
        self.library.jd_drag.argtypes = [ctypes.c_int]
        for name in ("jd_enter_mode", "jd_idle", "jd_close"):
            getattr(self.library, name).argtypes = []
        self.library.jd_sdk_version.argtypes = []
        self.library.jd_sdk_version.restype = ctypes.c_long
        if self.library.jd_sdk_version() != expected_version:
            raise RuntimeError("unexpected SDK version")

    def open(self, address):
        result = self.library.jd_open(*map(int, address.split(".")))
        if result != 1:
            self.close()
            raise RuntimeError("SDK connection failed")

    def read(self):
        values = (ctypes.c_double * 35)()
        if self.library.jd_read(values, len(values)) != 1:
            raise RuntimeError("SDK feedback unavailable")
        if not all(math.isfinite(v) for v in values):
            raise RuntimeError("non-finite SDK feedback")
        return dict(frame=int(values[0]), state=int(values[1]), error=int(values[2]),
                    impedance=int(values[3]), drag=int(values[4]), button=int(values[5]),
                    low_speed=int(values[6]),
                    q_deg=list(values[7:14]), velocity_deg_s=list(values[14:21]),
                    stiffness=list(values[21:28]), damping=list(values[28:35]))

    def configure(self):
        return self.library.jd_configure((ctypes.c_double * 7)(*STIFFNESS),
                                         (ctypes.c_double * 7)(*DAMPING))

    def mode(self):
        return self.library.jd_enter_mode()

    def drag(self, enabled):
        return self.library.jd_drag(int(enabled))

    def idle(self):
        return self.library.jd_idle()

    def close(self):
        if self.library.jd_close() != 1:
            raise RuntimeError("SDK release failed")


@contextmanager
def stop_signals():
    stopped = {"value": False}

    def request_stop(_signum, _frame):
        stopped["value"] = True

    signals = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
    previous = {s: signal.signal(s, request_stop) for s in signals}
    try:
        yield lambda: stopped["value"]
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


class JointDrag:
    def __init__(self, transport, *, clock=time, emit=print):
        self.transport, self.clock, self.emit = transport, clock, emit
        self.frame = None
        self.fresh_at = clock.monotonic()
        self.owns_mode = False

    def feedback(self):
        row = self.transport.read()
        now = self.clock.monotonic()
        if row["frame"] == self.frame or row["frame"] == 0:
            if now - self.fresh_at > .5:
                raise RuntimeError("SDK feedback has not advanced for 500ms")
            return None
        if self.frame is not None and now - self.fresh_at > .5:
            raise RuntimeError("SDK feedback gap exceeded 500ms")
        self.frame, self.fresh_at = row["frame"], now
        return row

    def wait(self, predicate, label, *, stopping=False, stop=lambda: False):
        end = self.clock.monotonic() + 3.
        while self.clock.monotonic() < end:
            if not stopping and stop():
                raise InterruptedError("startup interrupted")
            row = self.feedback()
            if row is not None:
                if not stopping and row["error"]:
                    raise RuntimeError(f"right arm error {row['error']}")
                if predicate(row):
                    return row
            self.clock.sleep(.005)
        raise RuntimeError(f"timeout waiting for {label}")

    def send(self, callback, label):
        end = self.clock.monotonic() + 1.
        while self.clock.monotonic() < end:
            result = callback()
            if result == 1:
                return
            if result != 0:
                raise RuntimeError(f"SDK command failed: {label}")
            self.clock.sleep(.005)
        raise RuntimeError(f"SDK busy: {label}")

    def shutdown(self):
        report = dict(drag_exit_confirmed=False, servo_off_confirmed=False, stationary_confirmed=False)
        errors = []
        # The IDLE attempt must still happen if drag exit or its feedback fails.
        try:
            self.send(lambda: self.transport.drag(False), "exit drag")
            self.wait(lambda row: row["drag"] == 0, "drag off", stopping=True)
            report["drag_exit_confirmed"] = True
        except Exception as exc:
            errors.append(str(exc))
        try:
            self.send(self.transport.idle, "servo off")
            self.wait(lambda row: row["state"] == 0, "servo off feedback", stopping=True)
            report["servo_off_confirmed"] = True
            since = None

            def stationary(row):
                nonlocal since
                if row["state"] != 0 or max(map(abs, row["velocity_deg_s"])) > math.degrees(.01):
                    since = None
                    return False
                if since is None:
                    since = self.clock.monotonic()
                return self.clock.monotonic() - since >= .2

            self.wait(stationary, "stationary after servo off", stopping=True)
            report["stationary_confirmed"] = True
        except Exception as exc:
            errors.append(str(exc))
        self.emit(json.dumps(dict(report, errors=errors), ensure_ascii=False))
        if errors:
            raise RuntimeError("退出状态未全部确认：" + "; ".join(errors))
        self.emit("已退出右臂关节拖动，并确认下使能、静止。")
        return report

    def run(self, address, stop):
        self.transport.open(address)
        try:
            row = self.wait(lambda row: True, "fresh feedback", stop=stop)
            if row["state"] != 0 or row["drag"] != 0:
                raise RuntimeError("右臂当前有其他控制模式，请先正常退出。")
            self.owns_mode = True
            self.send(self.transport.configure, "drag gains")
            self.wait(lambda row: all(abs(a-b) < 1e-4 for a,b in zip(row["stiffness"],STIFFNESS))
                      and all(abs(a-b) < 1e-5 for a,b in zip(row["damping"],DAMPING)),
                      "drag gain readback", stop=stop)
            if stop():
                raise InterruptedError("startup interrupted")
            self.send(self.transport.mode, "joint impedance")
            self.wait(lambda row: row["state"] == 3 and row["impedance"] == 1,
                      "joint impedance", stop=stop)
            self.wait(lambda row: row["state"] == 3 and row["impedance"] == 1
                      and row["low_speed"] == 1
                      and max(map(abs, row["velocity_deg_s"])) <= math.degrees(.01),
                      "stationary before joint drag", stop=stop)
            if stop():
                raise InterruptedError("startup interrupted")
            self.send(lambda: self.transport.drag(True), "joint drag")
            self.wait(lambda row: row["state"] == 3 and row["impedance"] == 1 and row["drag"] == 1,
                      "joint drag", stop=stop)
            self.emit("右臂关节拖动已开启。按住末端按钮拖动，松开按钮暂停；Ctrl+C 退出并下使能。")
            printed_at = -float("inf")
            while not stop():
                row = self.feedback()
                if row is not None:
                    if row["error"] or (row["state"], row["impedance"], row["drag"]) != (3,1,1):
                        raise RuntimeError("关节拖动状态丢失或控制器报错")
                    if self.clock.monotonic() - printed_at >= .5:
                        self.emit(json.dumps({"button_pressed":bool(row["button"]),
                                              "q_deg":[round(q,3) for q in row["q_deg"]]}))
                        printed_at = self.clock.monotonic()
                self.clock.sleep(.01)
        finally:
            try:
                if self.owns_mode:
                    self.shutdown()
            finally:
                self.transport.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path,
                        default=ROOT/"configs/deployment/sessions/hole_to_peg_25points.json")
    parser.add_argument("--preview", action="store_true", help="show configuration without loading SDK")
    parser.add_argument("--build-only", action="store_true", help="compile native interface only")
    args = parser.parse_args(argv)
    try:
        config = settings(args.config)
        if args.preview:
            print(json.dumps(dict(config, arm="right / B", stiffness=STIFFNESS, damping=DAMPING,
                                  hardware_connected=False, commands_sent=False), ensure_ascii=False, indent=2))
            return 0
        if args.build_only:
            print(build(config))
            return 0
        if config["allow_hardware"] is not True:
            raise ValueError("configuration disables hardware control")
        with stop_signals() as stop:
            with sdk_owner(config["sdk"]):
                native = build(config)
                JointDrag(Transport(native, config["expected_sdk_version"])).run(config["robot_ip"], stop)
        return 0
    except InterruptedError:
        print("启动已中断，退出流程已执行。")
        return 130
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"关节拖动程序退出：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
