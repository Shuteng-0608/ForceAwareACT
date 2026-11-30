"""Sensor FT + RGB + policy + HUD acceptance. Predictions are logged only.

The sole SDK owner is observe_sensor_ft_readonly.py with the motor-free shim.
Default preview does not import drivers, load weights, or connect hardware.
"""
import argparse
import json
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

import numpy as np

from force_aware_act.control.camera_input import camera_input_contract, prepare_camera_rgb

ROOT = Path(__file__).resolve().parents[2]
SERIALS = {'d455': '261822304024', 'd405': '260322275961'}


def parse_arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint', 'transport', 'sdk', 'ft-library', 'ft-calibration', 'output'):
        p.add_argument('--'+key, type=Path)
    p.add_argument('--session-config', type=Path, default=ROOT/'configs/deployment/command_session_sensor_ft.json')
    p.add_argument('--robot-ip', default='192.168.1.190')
    p.add_argument('--seconds', type=float, default=120.)
    p.add_argument('--hud-port', type=int, default=8787)
    p.add_argument('--execution-config', type=Path,
                   help='read only the execution section of a shared deployment session')
    p.add_argument('--query-hz', type=int, choices=(50,100), default=None,
                   help='override read-only query rate; ACT/Contact support 50/100 Hz')
    p.add_argument('--connect', action='store_true')
    p.add_argument('--operator-confirmed-no-contact', action='store_true')
    a = p.parse_args(argv)
    if not 0 < a.seconds <= 120 or not 1 <= a.hud_port <= 65535:
        p.error('seconds must be in (0,120], HUD port in 1..65535')
    if a.connect:
        if not a.operator_confirmed_no_contact:
            p.error('live tare requires stationary/no-contact confirmation')
        if any(getattr(a, key) is None for key in ('checkpoint','transport','sdk','ft_library','ft_calibration','output')):
            p.error('connected acceptance requires all input paths and a new output directory')
        if a.output.exists():
            p.error('output already exists')
    return a


def execution_config(args, chunk_len=20, camera_names=('d455','d405')):
    from force_aware_act.control.contracts import ShadowConfig
    from force_aware_act.control.deployment_model import resolve_prediction_age_ms
    values = {}
    if args.execution_config:
        payload = json.loads(args.execution_config.read_text())
        if payload.get('schema_version') != 'robot_deployment_session_v1':
            raise ValueError('execution-config requires a shared deployment session')
        values = {k:v for k,v in payload['execution'].items() if k != '_comments'}
        if set(values) & {'limits','goal','action_chunk_len','camera_names','mode','allow_motion','schema_version'}:
            raise ValueError('execution section cannot override read-only contracts')
    if args.query_hz is not None:
        values['query_hz'] = args.query_hz
    values['action_chunk_len'] = chunk_len
    values['camera_names'] = camera_names
    values['max_prediction_age_ms'] = resolve_prediction_age_ms(values.get('max_prediction_age_ms',200),chunk_len)
    return ShadowConfig(**values)


def append_feedback(buffer, row, available_ns, clock):
    """Validate same-frame compensated/tared SI input before causal buffering."""
    sensor = row['sensor_ft']
    ns = row['received_monotonic_ns']
    if not sensor['valid']:
        return False
    if sensor['source_ns'] != ns or sensor['frame_serial'] != row['frame_serial']:
        raise ValueError('sensor/actual-joint frame mismatch')
    if not 0 <= available_ns-ns <= 20_000_000:
        return False
    buffer.append_sensor_wrench(clock.map(ns), np.asarray(sensor['wrench_si']),
        frame_id=sensor['frame_id'], available_ns=clock.map(available_ns))
    buffer.append_state(clock.map(ns), np.asarray(row['qpos_rad']), available_ns=clock.map(available_ns))
    return True


def stats(values):
    return dict(count=len(values), p50=float(np.percentile(values,50)),
                p99=float(np.percentile(values,99)), max=float(max(values))) if len(values) else dict(count=0)


def prediction_record(inputs, output, ns, latency):
    """Record observation ages and distinguish ACT's absent force input."""
    source = inputs.source
    mask = inputs.online_force_sample_padding_mask
    return dict(anchor_ns=ns, model_ms=latency, motor_commands_sent=False,
                qpos_rad=source.qpos.tolist(),
                state_age_ms=(source.anchor_ns-source.state_timestamp_ns)/1e6,
                image_age_ms=[(source.anchor_ns-t)/1e6 for t in source.image_timestamps_ns],
                valid_force_samples=int((~mask).sum()) if mask is not None else 0,
                force_history_used=inputs.online_force_intervals is not None,
                prediction_shapes={k:list(v.shape) for k,v in output.items() if hasattr(v,'shape')},
                pred_action_rad=output['pred_action'].tolist())


def observer_command(args, feedback_rate_hz):
    """Launch only the motor-free observer, paced by the checkpoint data clock."""
    command = [sys.executable,'-u',str(ROOT/'scripts/deployment/observe_sensor_ft_readonly.py'),
               '--connect','--tare','--operator-confirmed-no-contact','--stream',
               '--seconds',str(args.seconds+40),'--robot-ip',args.robot_ip,
               '--poll-hz',str(feedback_rate_hz),'--output',str(args.output/'feedback')]
    for key in ('transport','sdk','ft_library','ft_calibration','session_config'):
        command += ['--'+key.replace('_','-'),str(getattr(args,key).resolve())]
    return command


def warm_live_observation(adapter, buffer, clock, lock, torch):
    """Warm the real image/history layout before timing; never publish actions."""
    begin = time.perf_counter()
    with lock:
        snapshot = buffer.observation_at(clock.map(time.monotonic_ns()))
    inputs = adapter.prepare_snapshot(snapshot)
    torch.cuda.synchronize()
    model_begin = time.perf_counter()
    output = adapter.predict_prepared(inputs, contact_latent_mode='zero')
    torch.cuda.synchronize()
    return dict(anchor_ns=snapshot.anchor_ns,
        model_ms=(time.perf_counter()-model_begin)*1000,
        full_ms=(time.perf_counter()-begin)*1000,
        prediction_shapes={k:list(v.shape) for k,v in output.items() if hasattr(v,'shape')},
        published_to_aggregation=False, motor_commands_sent=False)


def first_query_boundary(origin_ns, now_ns, period_ns):
    """Choose the next clock slot after child startup, without an old anchor."""
    return origin_ns+((now_ns-origin_ns)//period_ns+1)*period_ns


def main(argv=None):
    args = parse_arguments(argv)
    execution = execution_config(args)
    if not args.connect:
        print(json.dumps(dict(mode='disabled_preview', hardware_connected=False,
                              motor_commands_sent=False, predictions_only=True,
                              camera_input=camera_input_contract(),
                              execution=execution.to_dict())))
        return 0
    import torch
    import pyrealsense2 as rs
    from force_aware_act.real_robot.checkpoint import read_checkpoint
    from force_aware_act.inference.real_robot import RealRobotPolicyAdapter, RealRobotObservationBuffer, ObservationUnavailableError
    from force_aware_act.inference.realtime_gc import StaticGraphGCGuard
    from force_aware_act.control.deployment_model import adapter_contract, checkpoint_digest
    from force_aware_act.control.hud_telemetry import HudTelemetry
    from force_aware_act.visualization.deployment_hud import HudProcess, read_config
    from scripts.deployment.shadow_contact_readonly import ReceiveClock
    from force_aware_act.control.query_timing import QuerySchedule
    from force_aware_act.control.readonly_aggregation import ReadonlyAggregationProcess

    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(mode='sensor_policy_hud_readonly', motor_commands_sent=False,
                  camera_input=camera_input_contract(),
                  predictions_only=True, query_hz=execution.query_hz, execute_hz=100,
                  seconds_requested=args.seconds, errors=[])
    errors = report['errors']
    stop = threading.Event()
    handlers = {s:signal.signal(s, lambda *_: stop.set()) for s in (signal.SIGINT,signal.SIGTERM)}
    process = hud = guard = aggregation = schedule = None
    pipelines = []; threads = []; files = []
    counts = dict(feedback=0, accepted=0, stale_ipc=0, d455=0, d405=0, predictions=0, skipped=0)
    camera_times = {name:[] for name in SERIALS}; ipc_ms=[]; model_ms=[]; work_ms=[]; prediction_times=[]
    first_valid = []; first_prediction = None; elapsed = 0.
    deadline_misses = 0; anchor_to_publish_ms=[]
    try:
        torch.set_num_threads(4)
        checkpoint = read_checkpoint(args.checkpoint)
        adapter = RealRobotPolicyAdapter.from_checkpoint(checkpoint, device='cuda')
        names = tuple(adapter.data_config.camera_names)
        execution = execution_config(args, adapter.model.config.chunk_len, names)
        execution.validate_query_model(adapter.model_kind)
        report['execution'] = execution.to_dict()
        report['camera_input'] = camera_input_contract(names)
        report['feedback_sampling'] = dict(poll_hz=adapter.data_config.torque_rate_hz,
            source='checkpoint.data_config.torque_rate_hz',
            policy='fixed_monotonic_skip_missed_slots',
            timestamp_policy='actual_receive_same_frame_no_interpolation')
        counts = dict(feedback=0, accepted=0, stale_ipc=0, predictions=0, skipped=0,
                      **{name:0 for name in names})
        camera_times = {name:[] for name in names}
        report['model'] = dict(adapter_contract(adapter), checkpoint=str(args.checkpoint.resolve()),
                               checkpoint_sha256=checkpoint_digest(args.checkpoint), global_step=checkpoint.get('global_step'))
        del checkpoint
        warm = RealRobotObservationBuffer(adapter.data_config)
        anchor = 1_000_000_000
        for t in range(anchor-300_000_000, anchor, 3_333_333):
            warm.append_state(t, np.asarray(adapter.normalization['qpos_mean']))
            warm.append_sensor_wrench(t, np.zeros(6), frame_id=adapter.data_config.wrench_frame)
        for name in names:
            warm.append_image(name, anchor-1_000_000, np.zeros((480,640,3),dtype=np.uint8))
        for _ in range(5):
            adapter.predict(warm, anchor)
        torch.cuda.synchronize()
        del warm
        buffer = RealRobotObservationBuffer(adapter.data_config, image_capacity=4)
        lock = threading.Lock(); clock = ReceiveClock(); channel = HudTelemetry()
        goal = dict(goal_id='not selected', target_position_m=None,
                    config={'limits':{'torque_soft_nm':[17.5,6.5,5.,11.,1.,6.5,2.]}})

        if args.execution_config:
            task = json.loads(args.execution_config.read_text())
            if task.get('completion', {}).get('mode') == 'manual':
                goal.update(goal_id=None, completion_mode='manual',
                            config={'limits':task['limits']})
        hud = HudProcess(channel, read_config(ROOT/'configs/deployment/force_hud_sensor.json'),
                         goal, args.output/'hud', args.hud_port)
        report['hud_url'] = hud.url
        report['clock'] = dict(kind='fixed_epoch_offset_from_monotonic_receive',offset_ns=clock.offset_ns)
        guard = StaticGraphGCGuard().start()
        for name in names:
            serial = SERIALS[name]
            pipeline=rs.pipeline(); config=rs.config(); config.enable_device(serial)
            config.enable_stream(rs.stream.color,640,480,rs.format.rgb8,30)
            config.enable_stream(rs.stream.depth,640,480,rs.format.z16,30)
            profile=pipeline.start(config); pipelines.append((name,pipeline))
            for sensor in profile.get_device().query_sensors():
                if sensor.supports(rs.option.enable_auto_exposure):
                    sensor.set_option(rs.option.enable_auto_exposure,1)
            time.sleep(3)
        stderr = (args.output/'observer.stderr').open('x'); files.append(stderr)
        command = observer_command(args, adapter.data_config.torque_rate_hz)
        process=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=stderr,text=True,bufsize=1)

        def robot_worker():
            last_hud=0
            try:
                for line in process.stdout:
                    if stop.is_set() or not line.startswith('{"kind":"feedback",'):
                        continue
                    row=json.loads(line)['record']; now=time.monotonic_ns(); sensor=row['sensor_ft']
                    counts['feedback']+=1; ipc_ms.append((now-row['received_monotonic_ns'])/1e6)
                    if now-last_hud >= 10_000_000:
                        channel.publish(dict(record=row,bias_nm=None,bias_valid=sensor['valid'],
                            state='READONLY_PREDICTING' if sensor['valid'] else 'READONLY_TARING',
                            calibration_status='valid' if sensor['valid'] else 'collecting',
                            stop_reason=None,source_mode='readonly_feedback'))
                        last_hud=now
                    with lock:
                        accepted=append_feedback(buffer,row,now,clock)
                    if accepted:
                        counts['accepted']+=1
                        if not first_valid:first_valid.append(now)
                    elif sensor['valid']:counts['stale_ipc']+=1
                if not stop.is_set():raise RuntimeError('read-only observer exited unexpectedly')
            except Exception as exc:
                errors.append('feedback: '+str(exc)); stop.set()
                # Drain until EOF so observer can write its final report and release SDK.
                for _ in process.stdout:pass

        def camera_worker():
            last={name:None for name in names}
            try:
                while not stop.is_set():
                    for name,pipeline in pipelines:
                        frames=pipeline.poll_for_frames()
                        if not frames:continue
                        frame=frames.get_color_frame()
                        if not frame or frame.get_frame_number()==last[name]:continue
                        ns=time.monotonic_ns(); rgb=prepare_camera_rgb(name,np.asanyarray(frame.get_data()))
                        available=time.monotonic_ns()
                        with lock:buffer.append_image(name,clock.map(ns),rgb,available_ns=clock.map(available))
                        last[name]=frame.get_frame_number();counts[name]+=1;camera_times[name].append(ns)
                    time.sleep(.001)
            except Exception as exc:
                errors.append('camera: '+str(exc));stop.set()

        for fn in (robot_worker,camera_worker):
            thread=threading.Thread(target=fn,daemon=True);threads.append(thread);thread.start()
        ready_deadline=time.monotonic()+30
        while not stop.is_set() and (not first_valid or time.monotonic_ns()-first_valid[0]<300_000_000):
            if time.monotonic()>ready_deadline:raise RuntimeError('tare/history not ready within 30 s; inspect feedback report')
            stop.wait(.05)
        if stop.is_set():raise RuntimeError('read-only startup interrupted')
        aggregation=ReadonlyAggregationProcess(execution,args.output/'aggregation')
        report['startup_aggregation_ipc_warmup_ms'] = aggregation.startup_warmup_ms
        # Warm after every child/thread has initialized, immediately before the
        # timed query clock starts. Startup work is recorded and never published.
        report['startup_real_observation_warmup'] = warm_live_observation(
            adapter, buffer, clock, lock, torch)
        schedule=QuerySchedule(aggregation.origin_ns,execution)
        first_query_ns = first_query_boundary(schedule.origin_ns, time.monotonic_ns(), schedule.period_ns)
        report['first_query_scheduled_ns'] = first_query_ns
        stop.wait(max(0., (first_query_ns-time.monotonic_ns())/1e9))
        if stop.is_set():raise RuntimeError('read-only startup interrupted')
        print('READONLY_READY '+json.dumps({'hud':hud.url,'model':adapter.model_kind,
              'camera_names':list(names),
              'force_dim':adapter.data_config.force_dim,'query_hz':execution.query_hz,
              'aggregation':execution.aggregation,'execute_hz':100}),flush=True)
        started=time.monotonic()
        with (args.output/'predictions.jsonl').open('x',buffering=262144) as log:
            while not stop.is_set() and time.monotonic()-started<args.seconds:
                begin=time.perf_counter(); ns=schedule.begin(time.monotonic_ns())
                try:
                    with lock:snapshot=buffer.observation_at(clock.map(ns))
                    snapshot_done=time.perf_counter()
                    inputs=adapter.prepare_snapshot(snapshot)
                    torch.cuda.synchronize(); model_begin=time.perf_counter()
                    output=adapter.predict_prepared(inputs,contact_latent_mode='zero')
                    torch.cuda.synchronize(); latency=(time.perf_counter()-model_begin)*1000
                    completed=time.monotonic_ns()
                    model_ms.append(latency); prediction_times.append(ns); counts['predictions']+=1
                    if first_prediction is None:first_prediction=ns
                    row=prediction_record(inputs, output, ns, latency)
                    publish_begin=time.perf_counter()
                    aggregation.publish(row['pred_action_rad'],query_id=counts['predictions'],
                                        anchor_ns=ns,completed_ns=completed)
                    publish_ms=(time.perf_counter()-publish_begin)*1000
                    published=time.monotonic_ns()
                    deadline_misses += published >= ns+schedule.period_ns
                    anchor_to_publish_ms.append((published-ns)/1e6)
                    row.update(completed_ns=completed,published_ns=published,
                               snapshot_ms=(snapshot_done-begin)*1000,
                               prepare_and_transfer_ms=(model_begin-snapshot_done)*1000,
                               aggregation_publish_ms=publish_ms,
                               anchor_to_publish_ms=(published-ns)/1e6)
                except ObservationUnavailableError as exc:
                    counts['skipped']+=1;row=dict(anchor_ns=ns,skip=str(exc))
                log.write(json.dumps(row)+'\n')
                work_ms.append((time.perf_counter()-begin)*1000)
                next_query=schedule.finish(time.monotonic_ns())
                stop.wait(max(0,(next_query-time.monotonic_ns())/1e9))
        elapsed=time.monotonic()-started
    except Exception as exc:
        errors.append(type(exc).__name__+': '+str(exc))
    finally:
        stop.set()
        if aggregation is not None:
            try:
                report['aggregation']=aggregation.close()
                errors.extend('aggregation: '+e for e in report['aggregation']['errors'])
            except Exception as exc:errors.append('aggregation cleanup: '+str(exc))
        if process is not None:
            if process.poll() is None:process.terminate()
            try:process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                errors.append('observer cleanup timeout; SDK release unconfirmed')
            report['observer_exit_code']=process.poll()
        for thread in threads:thread.join(2)
        for name,pipeline in pipelines:
            try:pipeline.stop()
            except Exception as exc:errors.append(name+' cleanup: '+str(exc))
        if hud is not None:
            report['hud']=hud.close()
            errors.extend('HUD: '+e for e in report['hud'].get('errors',[]))
        if guard is not None:report['gc']=guard.snapshot();guard.close()
        for f in files:f.close()
        for s,handler in handlers.items():signal.signal(s,handler)
        path=args.output/'feedback/report.json'
        if path.exists():
            report['observer']=json.loads(path.read_text())
            errors.extend('observer: '+e for e in report['observer']['errors'])
            if not report['observer']['sdk_released']:errors.append('SDK release unconfirmed')
        report.update(counts=counts,inference_elapsed_s=elapsed,
            completed_hz=counts['predictions']/elapsed if elapsed else 0,
            model_ms=stats(model_ms),full_loop_ms=stats(work_ms),ipc_ms=stats(ipc_ms),
            prediction_interval_ms=stats(np.diff(prediction_times)/1e6),
            camera_interval_ms={name:stats(np.diff(ts)/1e6) for name,ts in camera_times.items()})
        report.update(query_schedule=schedule.report() if schedule else None,
                      prediction_deadline_misses=deadline_misses,
                      anchor_to_publish_ms=stats(anchor_to_publish_ms))
        # This is a rate acceptance, distinct from successful device/model I/O.
        a=report.get('aggregation',{})
        report['rate_passed']=bool(elapsed>=args.seconds and counts['predictions']>=.99*args.seconds*execution.query_hz
            and deadline_misses==0 and schedule and schedule.missed_slots==0
            and a.get('proposals',0)>0 and a.get('missing_after_start',1)==0 and a.get('skipped_ticks',1)==0)
        report['passed']=bool(not errors and counts['predictions'] and counts['skipped']==0
                              and report['rate_passed'] and report.get('observer',{}).get('sdk_released'))
        (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps({'passed':report['passed'],'counts':counts,'errors':errors,'report':str(args.output/'report.json')}),flush=True)
    return int(not report['passed'])


if __name__=='__main__':raise SystemExit(main())
