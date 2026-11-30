"""Point-move lifecycle with simulated feedback only; no hardware imports."""
from copy import deepcopy
import json
import math
from pathlib import Path
import socket
import subprocess
import sys

import pytest

from scripts.deployment import return_to_start as reset


class Clock:
    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def settings():
    return reset.load_settings(reset.ROOT / "configs/deployment/sessions/collection_stiffness.json")


class Transport:
    def __init__(self, config, *, arrive=True, accept_parameters=True, freeze=False):
        self.config = config
        self.arrive, self.accept_parameters, self.freeze = arrive, accept_parameters, freeze
        self.calls, self.serial = [], 0
        self.state, self.ratio = 0, 30
        self.q = [q + 0.03 for q in reset.TARGET_RAD]
        self.target_q = None
        self.closed = self.revoked = False

    def open(self, address):
        self.calls.append(("open", address))

    def read(self):
        if not self.freeze:
            self.serial += 1
        if self.target_q is not None and self.arrive:
            self.q = [current + 0.3 * (target - current) for current, target in zip(self.q, self.target_q)]
        return dict(frame_serial=self.serial, state=self.state, impedance_type=1, error_code=0,
                    qpos_rad=list(self.q), qvel_rad_s=[0.0] * 7,
                    velocity_ratio_percent=self.ratio, acceleration_ratio_percent=self.ratio,
                    tool_kine=[0.0] * 6, tool_dyn=[0.0] * 10,
                    joint_stiffness_nm_per_degree=self.config["baseline"]["joint_stiffness_nm_per_degree"],
                    joint_damping_ratio=self.config["baseline"]["joint_damping_ratio"])

    def configure(self, baseline):
        self.calls.append(("configure", deepcopy(baseline)))
        if self.accept_parameters:
            self.ratio = baseline["velocity_ratio_percent"]
        return "submitted"

    def enter_impedance(self):
        self.calls.append(("mode", None))
        self.state = 3
        return "submitted"

    def target(self, q, *, deadline_ns):
        self.calls.append(("target", (tuple(q), deadline_ns)))
        self.target_q = q
        return "submitted"

    def revoke_targets(self):
        self.calls.append(("revoke", None))
        self.revoked = True

    def servo_off(self):
        assert self.revoked
        self.calls.append(("servo_off", None))
        self.state = 0
        self.target_q = None
        return "submitted"

    def close(self):
        self.closed = True


def run(transport, config, **kwargs):
    return reset.PointMove(transport, config, clock=Clock(), emit=lambda _: None).run(**kwargs)


def test_exact_degrees_units_ratios_measured_arrival_and_shutdown():
    config = settings()
    transport = Transport(config)
    result = run(transport, config)
    names = [name for name, _ in transport.calls]
    assert names == ["open", "configure", "mode", "target", "revoke", "servo_off"]
    baseline = transport.calls[1][1]
    assert baseline["velocity_ratio_percent"] == baseline["acceleration_ratio_percent"] == 3
    assert transport.calls[3][1][0] == tuple(math.radians(x) for x in (-110, -90, 90, -110, 0, 0, 0))
    assert result["max_joint_error_deg"] <= 0.1
    assert result["servo_off_confirmed"] and transport.closed


def test_submitted_target_is_not_treated_as_arrival():
    config = settings()
    transport = Transport(config, arrive=False)
    with pytest.raises(RuntimeError, match="initial pose arrival"):
        run(transport, config, timeout_s=0.2)
    assert sum(name == "target" for name, _ in transport.calls) == 1
    assert transport.state == 0 and transport.revoked and transport.closed


@pytest.mark.parametrize("direction,extra,accepted", [
    (-1, 0.04, True), (-1, 0.06, False),
    (1, 0.04, True), (1, 0.06, False),
])
def test_reset_accepts_added_margin_but_still_rejects_outside_it(direction, extra, accepted):
    config = settings()
    transport = Transport(config)
    shared_path = reset.ROOT / "configs/deployment/sessions/collection_stiffness.json"
    shared = json.loads(shared_path.read_text())
    limit_name = "joint_min_rad" if direction < 0 else "joint_max_rad"
    transport.q[0] = shared["limits"][limit_name][0] + direction * extra
    if accepted:
        assert run(transport, config)["servo_off_confirmed"]
    else:
        with pytest.raises(RuntimeError, match="outside the configured task joint limits"):
            run(transport, config)
        assert [name for name, _ in transport.calls] == ["open"]
    assert transport.closed


def test_expansion_does_not_hide_invalid_source_limits(tmp_path):
    path = reset.ROOT / "configs/deployment/sessions/collection_stiffness.json"
    config = json.loads(path.read_text())
    config["limits"]["joint_max_rad"][0] = config["limits"]["joint_min_rad"][0] - 0.01
    invalid = tmp_path / "invalid.json"
    invalid.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="lower limits must be below upper limits"):
        reset.load_settings(invalid)


def test_no_mode_or_target_until_three_percent_readback():
    config = settings()
    transport = Transport(config, accept_parameters=False)
    with pytest.raises(RuntimeError, match="parameter readback"):
        run(transport, config)
    assert [name for name, _ in transport.calls] == ["open", "configure"]
    assert transport.closed


def test_cached_frames_do_not_confirm_stationarity():
    config = settings()
    transport = Transport(config, freeze=True)
    with pytest.raises(RuntimeError, match="stopped advancing"):
        run(transport, config)
    assert [name for name, _ in transport.calls] == ["open"]
    assert transport.closed


def test_existing_active_control_is_not_taken_over():
    config = settings()
    transport = Transport(config)
    transport.state = 3
    with pytest.raises(RuntimeError, match="IDLE"):
        run(transport, config)
    assert [name for name, _ in transport.calls] == ["open"]
    assert transport.closed


@pytest.mark.parametrize("field,value", [("error_code", 23), ("velocity_ratio_percent", 30),
                                        ("acceleration_ratio_percent", 30), ("impedance_type", 0)])
def test_fault_or_changed_parameters_stop_motion(field, value):
    config = settings()
    transport = Transport(config)
    original = transport.read

    def faulty_read():
        row = original()
        if transport.target_q is not None:
            row[field] = value
        return row
    transport.read = faulty_read
    with pytest.raises(RuntimeError):
        run(transport, config)
    assert transport.state == 0 and transport.revoked and transport.closed


def test_ctrl_c_requests_stop_and_releases_sdk():
    config = settings()
    transport = Transport(config)

    def interrupted_target(*args, **kwargs):
        raise KeyboardInterrupt
    transport.target = interrupted_target
    with pytest.raises(KeyboardInterrupt):
        run(transport, config)
    assert transport.state == 0 and transport.revoked and transport.closed


def test_broken_feedback_does_not_prevent_idle_submission():
    config = settings()
    transport = Transport(config)
    original = transport.read
    failed = False

    def broken_read():
        nonlocal failed
        if transport.target_q is not None:
            failed = True
        if failed:
            raise RuntimeError("feedback disconnected")
        return original()
    transport.read = broken_read
    messages = []
    move = reset.PointMove(transport, config, clock=Clock(), emit=messages.append)
    with pytest.raises(RuntimeError, match="feedback disconnected"):
        move.run()
    assert transport.state == 0 and transport.revoked and transport.closed
    assert any("停止状态未能确认" in message for message in messages)


def test_drift_after_servo_off_is_not_reported_as_success():
    config = settings()
    transport = Transport(config)
    original = transport.servo_off

    def drift():
        result = original()
        transport.q[0] += math.radians(0.2)
        return result
    transport.servo_off = drift
    with pytest.raises(RuntimeError, match="after servo off"):
        run(transport, config)
    assert transport.state == 0 and transport.closed


def test_busy_target_retries_only_before_submission():
    config = settings()
    transport = Transport(config)
    original = transport.target
    attempts = []

    def busy_once(q, **kwargs):
        attempts.append(q)
        return "busy" if len(attempts) == 1 else original(q, **kwargs)
    transport.target = busy_once
    run(transport, config)
    assert len(attempts) == 2 and sum(name == "target" for name, _ in transport.calls) == 1


def test_preview_works_outside_repo_without_loading_sdk(tmp_path):
    script = Path(reset.__file__)
    result = subprocess.run([sys.executable, str(script), "--preview"], cwd=tmp_path,
                            text=True, capture_output=True, check=True)
    preview = json.loads(result.stdout)
    assert preview["target_deg"] == list(reset.TARGET_DEG)
    assert not preview["hardware_connected"] and not preview["commands_sent"]
    assert preview["timeout_s"] == 30.0
    assert preview["extra_joint_margin_rad"] == 0.05
    assert preview["joint_min_rad"] == [-2.07, -1.69, 0.95, -2.06, -0.15, -0.35, -0.4]
    assert preview["joint_max_rad"] == [-0.92, -1.06, 1.84, -0.78, 0.56, 0.14, 0.27]
    assert preview["baseline"]["velocity_ratio_percent"] == 3
    assert preview["baseline"]["acceleration_ratio_percent"] == 3


def test_occupied_sdk_port_fails_before_yielding(tmp_path, monkeypatch):
    class Probe:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def bind(self, address):
            assert address == ("0.0.0.0", 4730)
            raise OSError("address already in use")
    monkeypatch.setattr(socket, "socket", lambda *args: Probe())
    with pytest.raises(RuntimeError, match="ui_EN.py"):
        with reset.sdk_owner(tmp_path / "sdk.so"):
            pytest.fail("must not connect")
