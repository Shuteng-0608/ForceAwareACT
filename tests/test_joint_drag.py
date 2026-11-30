"""Joint drag lifecycle and interrupt cleanup using simulated feedback."""
from copy import deepcopy
import json
import os
import signal

import pytest

from scripts.deployment import run_joint_drag as drag


class Clock:
    def __init__(self):
        self.now = 0.

    def monotonic(self):
        return self.now

    def sleep(self, dt):
        self.now += dt


class Transport:
    def __init__(self, *, state=0, exit_error=False, idle_error=False, freeze=False):
        self.calls = []
        self.state, self.drag_type, self.frame = state, 0, 0
        self.exit_error, self.idle_error, self.freeze = exit_error, idle_error, freeze
        self.k, self.d = [0.] * 7, [0.] * 7
        self.closed = False

    def open(self, address):
        self.calls.append("open")

    def read(self):
        self.frame += int(not self.freeze)
        return dict(frame=self.frame, state=self.state, error=0, impedance=1, drag=self.drag_type,
                    low_speed=1,
                    button=0, q_deg=[0.] * 7, velocity_deg_s=[0.] * 7,
                    stiffness=self.k, damping=self.d)

    def configure(self):
        self.calls.append("configure")
        self.k, self.d = drag.STIFFNESS, drag.DAMPING
        return 1

    def mode(self):
        self.calls.append("mode")
        self.state = 3
        return 1

    def drag(self, enabled):
        self.calls.append("drag_on" if enabled else "drag_off")
        if not enabled and self.exit_error:
            return -1
        self.drag_type = int(enabled)
        return 1

    def idle(self):
        self.calls.append("idle")
        if not self.idle_error:
            self.state = 0
        return 1

    def close(self):
        self.calls.append("close")
        self.closed = True


def test_drag_then_stop_exits_drag_disables_and_closes():
    clock = Clock()
    transport = Transport()
    lines = []
    drag.JointDrag(transport, clock=clock, emit=lines.append).run("192.168.1.190", lambda: clock.now >= .05)
    assert transport.calls == ["open","configure","mode","drag_on","drag_off","idle","close"]
    report = next(json.loads(line) for line in lines if line.startswith('{"drag_exit_confirmed"'))
    assert report["drag_exit_confirmed"] and report["servo_off_confirmed"] and report["stationary_confirmed"]
    assert transport.closed


def test_ctrl_c_during_mode_transition_still_disables():
    clock = Clock()
    transport = Transport()

    def interrupted():
        raise KeyboardInterrupt

    transport.mode = interrupted
    with pytest.raises(KeyboardInterrupt):
        drag.JointDrag(transport, clock=clock, emit=lambda _:None).run("192.168.1.190",lambda:False)
    assert transport.calls[-3:] == ["drag_off","idle","close"]


def test_drag_exit_failure_does_not_skip_servo_off():
    clock = Clock()
    transport = Transport(exit_error=True)
    with pytest.raises(RuntimeError, match="退出状态"):
        drag.JointDrag(transport, clock=clock, emit=lambda _:None).run("192.168.1.190",lambda: clock.now > .01)
    assert transport.calls[-3:] == ["drag_off","idle","close"]
    assert transport.state == 0


def test_unconfirmed_servo_off_is_reported_as_failure():
    clock = Clock()
    transport = Transport(idle_error=True)
    with pytest.raises(RuntimeError, match="servo off feedback"):
        drag.JointDrag(transport, clock=clock, emit=lambda _:None).run("192.168.1.190",lambda: clock.now > .01)
    assert transport.closed


def test_preexisting_active_mode_is_not_taken_over():
    transport = Transport(state=3)
    with pytest.raises(RuntimeError, match="其他控制模式"):
        drag.JointDrag(transport, clock=Clock(), emit=lambda _:None).run("192.168.1.190",lambda:False)
    assert transport.calls == ["open","close"]


def test_frozen_feedback_during_startup_sends_no_mode():
    transport = Transport(freeze=True)
    with pytest.raises(RuntimeError, match="500ms"):
        drag.JointDrag(transport, clock=Clock(), emit=lambda _:None).run("192.168.1.190",lambda:False)
    assert transport.calls == ["open","close"]


def test_repeated_signals_only_set_stop_and_restore_handlers():
    original = signal.getsignal(signal.SIGINT)
    with drag.stop_signals() as stopped:
        assert not stopped()
        handler = signal.getsignal(signal.SIGINT)
        handler(signal.SIGINT, None)
        handler(signal.SIGINT, None)
        assert stopped()
    assert signal.getsignal(signal.SIGINT) == original


def test_actual_sigint_exits_drag_and_disables():
    transport = Transport()
    clock = Clock()
    original_sleep = clock.sleep
    sent = False

    def interrupt_when_dragging(dt):
        nonlocal sent
        if transport.drag_type == 1 and not sent:
            sent = True
            os.kill(os.getpid(), signal.SIGINT)
        original_sleep(dt)

    clock.sleep = interrupt_when_dragging
    with drag.stop_signals() as stopped:
        drag.JointDrag(transport, clock=clock, emit=lambda _:None).run("192.168.1.190",stopped)
    assert sent and transport.calls[-3:] == ["drag_off","idle","close"]


def test_preview_loads_no_sdk(monkeypatch,capsys):
    config = dict(allow_hardware=True, sdk="/example/sdk.so", robot_ip="192.168.1.190")
    monkeypatch.setattr(drag,"settings",lambda _:deepcopy(config))
    monkeypatch.setattr(drag,"build",lambda _:pytest.fail("preview compiled native code"))
    monkeypatch.setattr(drag,"Transport",lambda *_:pytest.fail("preview loaded SDK"))
    assert drag.main(["--preview"]) == 0
    preview=json.loads(capsys.readouterr().out)
    assert not preview["hardware_connected"] and not preview["commands_sent"]
