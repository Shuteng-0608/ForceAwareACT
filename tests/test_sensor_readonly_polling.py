"""Acquisition-rate reads without catch-up bursts, invented samples or motors."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.deployment import observe_sensor_ft_readonly as observer
from scripts.deployment.shadow_sensor_readonly import (
    first_query_boundary, observer_command, warm_live_observation,
)


@pytest.mark.parametrize('rate', [0, -1, float('nan'), float('inf'), 1001])
def test_invalid_feedback_clock_is_rejected(rate):
    with pytest.raises(ValueError, match='poll-hz'):
        observer.feedback_poll_schedule(1_000_000_000, rate)


def test_300hz_fixed_clock_skips_stalls_instead_of_catching_up():
    origin = 1_000_000_000
    schedule = observer.feedback_poll_schedule(origin, 300)
    assert schedule.period_ns == 3_333_333
    schedule.begin(origin + 70_000)
    next_poll = schedule.finish(origin + 400_000)
    assert next_poll == origin + schedule.period_ns  # Work does not add period drift.
    with pytest.raises(ValueError, match='scheduled time'):
        schedule.begin(next_poll - 1)
    schedule.begin(next_poll + 20_000)
    after_stall = origin + 100_000_000
    next_poll = schedule.finish(after_stall)
    assert after_stall < next_poll <= after_stall + schedule.period_ns
    assert schedule.missed_slots > 20
    assert schedule.cycles == 2


@pytest.mark.parametrize('rate', [250, 300])
def test_parent_passes_checkpoint_clock_only_to_readonly_observer(tmp_path, rate):
    args = SimpleNamespace(seconds=60, robot_ip='192.168.1.190', output=tmp_path/'run',
        transport=tmp_path/'readonly.so', sdk=tmp_path/'sdk.so',
        ft_library=tmp_path/'ft.so', ft_calibration=tmp_path/'calibration.yaml',
        session_config=tmp_path/'session.json')
    command = observer_command(args, rate)
    assert command[command.index('--poll-hz')+1] == str(rate)
    assert command[command.index('--seconds')+1] == '100'
    assert command[2].endswith('/observe_sensor_ft_readonly.py')
    assert '--connect' in command and '--tare' in command and '--stream' in command
    assert '--operator-confirmed-no-contact' in command
    assert not {'--enable-control', '--prepare-only'} & set(command)


def test_observer_reads_actual_frames_at_300hz_and_releases_without_motor_calls(
        tmp_path, monkeypatch, capsys):
    from force_aware_act.control import sensor_readonly

    class Clock:
        now = 1_000_000_000

        def monotonic(self): return self.now / 1e9
        def monotonic_ns(self): return self.now
        def sleep(self, duration): self.now += round(duration * 1e9)

    clock = Clock()
    calls, received = [], []

    class Transport:
        def __init__(self, *args): pass
        def open(self, address): calls.append('open')
        def read(self):
            # Vary read latency and simulate a scheduler stall. These are actual
            # receive stamps, deliberately different from the scheduled grid.
            clock.now += 35_000_000 if len(received) == 4 else 120_000
            ns = clock.now
            received.append(ns)
            return dict(received_monotonic_ns=ns, frame_serial=len(received),
                error_code=0, state=0, impedance_type=0, tool_kine=[0.]*6,
                tool_dyn=[0.]*10, qpos_rad=[ns/1e9]*7)
        def close(self): calls.append('release')

    class Sensor:
        tare = None
        def __init__(self, *args, **kwargs): pass
        def process(self, row, **kwargs):
            result = dict(source_ns=row['received_monotonic_ns'],
                frame_serial=row['frame_serial'], processing_ms=.01,
                compensated_si=[row['qpos_rad'][0]]*6)
            row['sensor_ft'] = result
            return result
        def report(self): return dict(tare=None)
        def close(self): calls.append('sensor_close')

    monkeypatch.setattr(observer, 'time', clock)
    monkeypatch.setattr(observer, 'SensorFT', Sensor)
    monkeypatch.setattr(observer.SessionOptions, 'read', lambda _:SimpleNamespace(ft_tare_window_s=5.))
    monkeypatch.setattr(sensor_readonly, 'SensorReadOnlyTransport', Transport)
    output = tmp_path/'observation'
    arguments = ['--transport', 'readonly.so', '--sdk', 'sdk.so', '--ft-library', 'ft.so',
        '--ft-calibration', 'calibration.yaml', '--connect', '--stream',
        '--seconds', '.1', '--output', str(output)]
    assert observer.main(arguments) == 0
    report = json.loads((output/'report.json').read_text())
    rows = [json.loads(line) for line in (output/'feedback.jsonl').read_text().splitlines()]
    assert [row['received_monotonic_ns'] for row in rows] == received
    assert len(received) < 30  # Stall did not produce a burst of compensating reads.
    assert report['poll_hz'] == 300 and report['polling']['missed_poll_slots'] >= 10
    assert report['polling']['polls'] == len(rows)
    assert report['sdk_released'] and not report['motor_commands_sent']
    assert not report['mode_or_parameters_changed'] and not report['servo_commands_sent']
    assert calls == ['open', 'release', 'sensor_close']
    for row in rows:
        assert row['sensor_ft']['source_ns'] == row['received_monotonic_ns']
        assert row['sensor_ft']['frame_serial'] == row['frame_serial']
        np.testing.assert_equal(row['sensor_ft']['compensated_si'], [row['qpos_rad'][0]]*6)
    streamed = [json.loads(s)['record'] for s in capsys.readouterr().out.splitlines()
                if s.startswith('{"kind":"feedback",')]
    assert streamed == rows


@pytest.mark.parametrize('period_ns', [10_000_000, 20_000_000])
def test_first_timed_query_uses_a_future_boundary_after_child_startup(period_ns):
    origin = 1_000_000_000
    for delay in (0, 1, period_ns-1, period_ns, 381_234_567):
        now = origin+delay
        boundary = first_query_boundary(origin, now, period_ns)
        assert now < boundary <= now+period_ns
        assert (boundary-origin) % period_ns == 0


def test_real_observation_warmup_uses_causal_adapter_without_publishing():
    import threading
    calls=[]
    snapshot=SimpleNamespace(anchor_ns=12_345)
    inputs=object()
    def observation_at(anchor):
        calls.append(('snapshot',anchor));return snapshot
    def prepare(value):
        assert value is snapshot
        calls.append(('prepare',));return inputs
    def predict(value, **kwargs):
        assert value is inputs and kwargs=={'contact_latent_mode':'zero'}
        calls.append(('predict',))
        return {'pred_action':np.ones((100,7)), 'pred_force':np.zeros((4,6))}
    adapter=SimpleNamespace(prepare_snapshot=prepare,predict_prepared=predict)
    buffer=SimpleNamespace(observation_at=observation_at)
    clock=SimpleNamespace(map=lambda value:value+50)
    torch=SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda:calls.append(('sync',))))
    report=warm_live_observation(adapter,buffer,clock,threading.Lock(),torch)
    assert [item[0] for item in calls]==['snapshot','prepare','sync','predict','sync']
    assert report['anchor_ns']==snapshot.anchor_ns
    assert report['prediction_shapes']=={'pred_action':[100,7],'pred_force':[4,6]}
    assert not report['published_to_aggregation'] and not report['motor_commands_sent']
    assert report['full_ms']>=report['model_ms']>=0
    assert 'pred_action' not in report  # Predictions stay local to warmup.
