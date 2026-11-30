"""Contact controller entry point. Default: print plan, without loading devices."""
import argparse
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import queue
import signal
import threading
import time

import numpy as np

from force_aware_act.control.command_session import SessionOptions
from force_aware_act.control.goal_selection import DEFAULT_PROFILE, select_goal
from force_aware_act.control.deployment_model import validate_action_horizon, manifest_camera_names, force_prediction_record
from force_aware_act.control.camera_input import (
    CAMERA_ROTATION_DEGREES, camera_input_contract, prepare_camera_rgb, save_input_snapshot,
    save_run_camera_photos,
)
from force_aware_act.control.policy_input_recording import InputRecordingOptions, PolicyInputRecorder
from force_aware_act.control.video_recording import VideoRecorder, video_plan

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_SHA256 = "a5999aa40c8a39111366fbbcd9ae99301e70b302a435cffd5b1f63bfc194a855"
VALIDATED_CHECKPOINTS = {
    "contact": CHECKPOINT_SHA256,
    "act": "a4d6abb6fa8b1674cca088086d10523ff279050c0d113371c67b7f87495a6989",
}


def validate_checkpoint(path, policy_kind, manifest=None):
    """Stream the pinned training checkpoint before importing device libraries."""
    expected = manifest["checkpoint_sha256"] if manifest else VALIDATED_CHECKPOINTS[policy_kind]
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"checkpoint differs from the validated {policy_kind} model")
    return expected


def save_first_policy_input(output, observation, *, recording_enabled, camera_names=None):
    """Use the same opt-in switch for startup and sequential RGB recording."""
    if not recording_enabled:
        return dict(status='disabled')
    if observation is None:
        return dict(status='no_prediction')
    if camera_names is None:
        return save_input_snapshot(output/'first_policy_input', observation)
    return save_input_snapshot(output/'first_policy_input', observation, camera_names=camera_names)


def parse_arguments(argv=None, *, policy_kind="contact", deployment=None):
    VALIDATED_CHECKPOINTS[policy_kind]
    parser = argparse.ArgumentParser(description=f"{policy_kind.upper()} controller; default is disabled preview")
    parser.add_argument("--goal-id", required=deployment is None)
    parser.add_argument("--controller-profile", type=Path, default=DEFAULT_PROFILE)
    parser.add_argument("--session-config", type=Path, default=ROOT/"configs/deployment/command_session.json")
    parser.add_argument("--enable-control", action="store_true",
                        help="future explicit hardware run: config must also enable hardware; mode/parameter commands are included")
    parser.add_argument("--operator-confirmed-no-contact", action="store_true")
    parser.add_argument("--prepare-only", action="store_true",
                        help="with explicit hardware authorization: configure/verify/zero, then stop; no policy targets")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--model-manifest", type=Path, help="CPU-inspected sensor checkpoint contract")
    parser.add_argument("--ft-calibration", type=Path, help="latest independently calibrated parameter file")
    parser.add_argument("--ft-library", type=Path, help="local compiled compensation core")
    parser.add_argument("--transport", type=Path)
    parser.add_argument("--sdk", type=Path)
    parser.add_argument("--robot-ip", default="192.168.1.190")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--record-video", action="store_true", help="save camera RGB MP4s and frame timestamps")
    parser.add_argument("--seconds", type=float, default=5.)
    parser.add_argument("--hud", action="store_true", help="optional independent localhost force HUD")
    parser.add_argument("--hud-config", type=Path, default=None)
    parser.add_argument("--hud-port", type=int, default=8787)
    args = parser.parse_args(argv)
    try:
        selected = deployment.selection if deployment else select_goal(args.goal_id, args.controller_profile)
        options = deployment.options if deployment else SessionOptions.read(args.session_config)
        args.deployment_snapshot = deployment.snapshot() if deployment else None
        args.model_inference = json.loads(deployment.inference_json) if deployment else {
            "contact_latent_mode": "zero", "deterministic_prior": True}
        args.input_recording_options = InputRecordingOptions.from_dict(
            json.loads(deployment.recording_json) if deployment else {})
        args.input_recording_options.validate_duration(args.seconds)
        args.model_manifest_data = None
        if args.model_manifest:
            from force_aware_act.control.deployment_model import validate_manifest
            args.model_manifest_data = validate_manifest(json.loads(deployment.model_manifest_json)
                if deployment else json.loads(args.model_manifest.read_text()))
            if policy_kind == "act" and args.model_manifest_data["model_kind"] != "act":
                raise ValueError("ACT entry requires an ACT checkpoint")
            selected = replace(selected, config=replace(selected.config,
                camera_names=manifest_camera_names(args.model_manifest_data)))
        selected.config.validate_query_model(
            args.model_manifest_data['model_kind'] if args.model_manifest_data else policy_kind)
        if args.ft_calibration or args.ft_library:
            options = replace(options,
                ft_calibration_file=str(args.ft_calibration.resolve()) if args.ft_calibration else options.ft_calibration_file,
                ft_compensation_library=str(args.ft_library.resolve()) if args.ft_library else options.ft_compensation_library)
        if args.model_manifest and not options.ft_calibration_file:
            raise ValueError("sensor model requires FT calibration and compensation library")
        if args.hud_config is None:
            args.hud_config = ROOT/("configs/deployment/force_hud_sensor.json" if options.ft_calibration_file
                                    else "configs/deployment/force_hud.json")
        if args.hud and not 1 <= args.hud_port <= 65535:
            raise ValueError("hud-port must be 1..65535")
        if args.hud:
            # Inspect presentation settings only; no device/process startup here.
            config = json.loads(args.hud_config.read_text())
            if config.get('schema_version') != 'deployment_force_hud_v1':
                raise ValueError('unsupported HUD config')
            if bool(options.ft_calibration_file) != (config.get('source_kind') == 'right_ft_sensor'):
                raise ValueError('HUD source must match session FT/legacy source')
        if args.enable_control:
            if not options.allow_hardware or not args.operator_confirmed_no_contact:
                raise ValueError("hardware disabled: config allow_hardware=true and a current no-contact confirmation are required")
            if not all(getattr(args, k) is not None for k in ("checkpoint", "transport", "sdk", "output")):
                raise ValueError("enabled run requires --checkpoint --transport --sdk --output")
            if not np.isfinite(args.seconds) or not 0 < args.seconds <= 180:
                raise ValueError("seconds must be in (0,180]")
            if args.prepare_only and args.seconds > 5:
                raise ValueError("initial preparation-only observation is limited to 5 seconds")
            if args.output.exists():
                raise ValueError("output exists; each run needs a new directory")
        if args.deployment_snapshot is not None:
            args.deployment_snapshot['run'] = {
                'seconds': args.seconds, 'prepare_only': args.prepare_only,
                'enable_control': args.enable_control,
                'output': str(args.output.resolve()) if args.output else None}
    except (ValueError, OSError, TypeError, KeyError) as exc:
        parser.error(str(exc))
    return args, selected, options


def with_model_horizon(selected, chunk_len):
    """Use the checkpoint horizon consistently in previews and live execution."""
    return replace(selected, config=replace(selected.config,
        action_chunk_len=chunk_len,
        max_prediction_age_ms=min(selected.config.max_prediction_age_ms, chunk_len*10.)))


def describe(selected, options, *, prepare_only=False, policy_kind="contact", manifest=None, input_recording=None):
    if manifest is not None:
        selected = with_model_horizon(selected, manifest['action_chunk_len'])
    return {"mode": "disabled_preview", "hardware_connected": False, "commands_sent": False,
            "camera_input": camera_input_contract(selected.config.camera_names),
            "input_recording": (input_recording or InputRecordingOptions()).plan(selected.config.camera_names),
            "model_kind": policy_kind, "checkpoint_sha256": manifest["checkpoint_sha256"] if manifest else VALIDATED_CHECKPOINTS[policy_kind],
            "model_manifest": manifest,
            "policy_inputs": [f"RGB {name}" for name in selected.config.camera_names] + ["qpos_rad"] +
                             ([] if policy_kind == "act" else ["sensor_wrench_history" if manifest else "external_torque_history"]),
            "external_torque_safety_enabled": selected.config.limits.joint_external_torque_protection_enabled,
            "camera_snapshots": {"enabled": True, "camera_names": list(selected.config.camera_names),
                                 "start": "camera_snapshots/start", "end": "camera_snapshots/end",
                                 "start_timing": "before controller startup",
                                 "end_timing": "after stop handling and SDK owner exit"},
            "requested_future_mode": "prepare_only" if prepare_only else "policy_targets",
            "goal_selection": selected.to_dict(), "session": asdict(options),
            "sequence": ["fresh stationary feedback", "right parameters packet", "parameter echo +250ms",
                         "pure right impedance mode packet", "mode and parameter echo +250ms",
                         ("5s or longer no-contact sensor tare in final mode" if options.ft_calibration_file else "2s no-contact software calibration in final mode"),
                         f"fresh observations and [{selected.config.action_chunk_len},7] prediction",
                         f"{selected.config.query_hz}Hz inference / 100Hz aggregation and guarded target submission",
                         ("protective fault: revoke targets and immediately request IDLE; confirm feedback and standstill"
                          if options.servo_off_on_fault else "protective fault: revoke targets / observe standstill / optional servo off"),
                         "normal completion or time limit: revoke targets / observe standstill / optional servo off"],
            "stop_limit": ("protective IDLE submission needs controller feedback and measured standstill confirmation; no zero-force requirement"
                           if options.servo_off_on_fault else
                           "ceasing targets can retain the last target; communication loss cannot confirm standstill")}


def run_live(args, selected, options, *, policy_kind="contact"):
    """One owner across new controller runs sharing the validated SDK directory."""
    if not args.enable_control or not options.allow_hardware or not args.operator_confirmed_no_contact:
        raise ValueError("live execution disabled")
    import fcntl
    with (args.sdk.resolve().parent/".right_arm_control.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _run_live_owned(args, selected, options, policy_kind=policy_kind)


def _run_live_owned(args, selected, options, *, policy_kind="contact"):
    """Devices are initialized only after explicit CLI/config gates pass."""
    if not args.enable_control or not options.allow_hardware or not args.operator_confirmed_no_contact:
        raise ValueError("live execution disabled")
    manifest = getattr(args, "model_manifest_data", None)
    checkpoint_sha256 = validate_checkpoint(args.checkpoint, policy_kind, manifest)
    # Preflight transport files before starting cameras or creating a child.
    build = json.loads(args.transport.with_suffix(".json").read_text())
    if (hashlib.sha256(args.sdk.read_bytes()).hexdigest() != options.expected_sdk_sha256
            or build["sdk_sha256"] != options.expected_sdk_sha256
            or build["sdk_path"] != str(args.sdk.resolve())
            or build["shim_sha256"] != hashlib.sha256(args.transport.read_bytes()).hexdigest()):
        raise ValueError("transport/SDK fingerprint mismatch")
    if options.ft_calibration_file:
        from force_aware_act.control.sensor_ft import SensorFT
        if build["abi"] != 3:
            raise ValueError("sensor deployment requires transport ABI 3")
        preflight = SensorFT(options.ft_calibration_file, options.ft_compensation_library,
                             window_s=options.ft_tare_window_s)
        preflight.close()
    import torch
    import pyrealsense2 as rs
    from force_aware_act.control.command_worker import CommandProcess
    from force_aware_act.real_robot.checkpoint import read_checkpoint
    from force_aware_act.inference.real_robot import RealRobotPolicyAdapter, RealRobotObservationBuffer, ObservationUnavailableError
    from force_aware_act.inference.realtime_gc import StaticGraphGCGuard
    from force_aware_act.control.query_timing import QuerySchedule
    from scripts.deployment.shadow_contact_readonly import ReceiveClock

    torch.set_num_threads(4)
    adapter = RealRobotPolicyAdapter.from_checkpoint(read_checkpoint(args.checkpoint), device="cuda")
    if adapter.model_kind != policy_kind:
        raise ValueError(f"{policy_kind} checkpoint required")
    validate_action_horizon(adapter.model.config.chunk_len, policy_kind)
    if (adapter.data_config.action_rate_hz != 100
            or tuple(adapter.data_config.camera_names) != selected.config.camera_names):
        raise ValueError("checkpoint differs from the 100Hz/selected-camera execution contract")
    if adapter.data_config.uses_wrench_sensor:
        from force_aware_act.control.deployment_model import adapter_contract
        contract = adapter_contract(adapter)
        if not manifest or any(manifest.get(k) != v for k, v in contract.items()):
            raise ValueError("checkpoint and sensor deployment manifest disagree")
        if not options.ft_calibration_file:
            raise ValueError("sensor checkpoint requires current calibration parameters")
    elif manifest:
        raise ValueError("sensor manifest cannot be used with joint-estimate checkpoint")
    selected = with_model_horizon(selected, adapter.model.config.chunk_len)
    # CUDA initialization completes before any robot connection or mode packet.
    warm = RealRobotObservationBuffer(adapter.data_config)
    anchor = 1_000_000_000
    for t in range(anchor-210_000_000, anchor, 3_333_333):
        warm.append_state(t, np.asarray(adapter.normalization["qpos_mean"]))
        if adapter.data_config.uses_wrench_sensor:
            warm.append_sensor_wrench(t, np.zeros(6), frame_id=adapter.data_config.wrench_frame)
        else:
            warm.append_external_torque(t, np.zeros(7), qpos=np.asarray(adapter.normalization["qpos_mean"]))
    for name in adapter.data_config.camera_names:
        warm.append_image(name, anchor-1_000_000, np.zeros((480,640,3), dtype=np.uint8))
    for _ in range(5):
        adapter.predict(warm, anchor, contact_latent_mode=args.model_inference['contact_latent_mode'])
    torch.cuda.synchronize()
    args.output.mkdir(parents=True, exist_ok=False)
    record_video = getattr(args, 'record_video', False)
    (args.output/"run_config.json").write_text(json.dumps({"goal": selected.to_dict(), "session": asdict(options),
        "model_kind": policy_kind, "checkpoint_sha256": checkpoint_sha256,
        "camera_input": camera_input_contract(selected.config.camera_names),
        "input_recording": args.input_recording_options.plan(selected.config.camera_names),
        "video_recording": video_plan(record_video, selected.config.camera_names),
        "model_manifest": manifest, "transport_build": build, "seconds": args.seconds,
        "deployment_configuration": args.deployment_snapshot, "model_inference": args.model_inference,
        "hud": {"enabled":args.hud,"port":args.hud_port,
                "config_sha256":hashlib.sha256(args.hud_config.read_bytes()).hexdigest() if args.hud else None}}, indent=2)+"\n")
    buffer = RealRobotObservationBuffer(adapter.data_config, image_capacity=4)
    clock = ReceiveClock()
    lock, done, calibrated = threading.Lock(), threading.Event(), threading.Event()
    errors, pipelines, threads = [], [], []
    gc_guard = StaticGraphGCGuard()
    monitor = None
    video = None
    video_report = dict(status='not_started' if record_video else 'disabled')
    hud, hud_channel, hud_report = None, None, None
    predictions, skips, latencies = 0, 0, []
    schedule = None
    prediction_deadline_misses = 0
    first_sensor_ns = None
    run_photos = {'start': {'status': 'not_captured'}, 'end': {'status': 'not_captured'}}
    control_report = None
    first_policy_observation = None
    input_recorder = PolicyInputRecorder(args.input_recording_options, camera_names=selected.config.camera_names)

    stop_reason = None

    def request_stop(*, reason='parent_stop'):
        nonlocal stop_reason
        if stop_reason is None:
            stop_reason = reason
        done.set()
        if monitor is not None:
            monitor.stop(stop_reason)

    def operator_interrupt(*_):
        nonlocal stop_reason
        if stop_reason is None:
            stop_reason = 'operator_interrupt'
        if monitor is not None:
            monitor.stop(stop_reason)

    old_signals = {s: signal.signal(s, operator_interrupt) for s in (signal.SIGINT, signal.SIGTERM)}

    def guarded(fn):
        try:
            fn()
        except Exception as exc:
            errors.append({"worker": fn.__name__, "message": str(exc)})
            request_stop()

    def receive_feedback():
        nonlocal first_sensor_ns
        while not done.is_set():
            try:
                item = monitor.feedback_out.get(timeout=.02)
            except queue.Empty:
                if not monitor.process.is_alive():
                    request_stop()
                continue
            f = item["feedback"]
            calibrated.set()
            received, available = clock.map(f["timestamp_ns"]), clock.map(time.monotonic_ns())
            with lock:
                buffer.append_state(received, np.asarray(f["q_rad"]), available_ns=available)
                input_recorder.note_state(received, available, f["q_rad"])
                if adapter.data_config.uses_wrench_sensor:
                    sensor = item["record"]["sensor_ft"]
                    if not sensor["valid"] or sensor["source_ns"] != f["timestamp_ns"]:
                        raise ValueError("model FT sample is not valid or from the same frame")
                    buffer.append_sensor_wrench(received, np.asarray(sensor["wrench_si"]),
                                                frame_id=sensor["frame_id"], available_ns=available)
                    if first_sensor_ns is None:
                        first_sensor_ns = received
                else:
                    buffer.append_external_torque(received, np.asarray(f["external_nm"]),
                                                  qpos=np.asarray(f["q_rad"]), available_ns=available)

    def receive_cameras():
        last = {}
        while not done.is_set():
            for name, pipeline in pipelines:
                frames = pipeline.poll_for_frames()
                frame = frames.get_color_frame() if frames else None
                if not frame or last.get(name) == frame.get_frame_number():
                    continue
                received = time.monotonic_ns()
                rgb = prepare_camera_rgb(name, np.asanyarray(frame.get_data()))
                available = time.monotonic_ns()
                with lock:
                    buffer.append_image(name, clock.map(received), rgb, available_ns=clock.map(available))
                if monitor is not None:
                    monitor.publish("camera", name=name, received_ns=received,
                                    available_ns=available, published_ns=time.monotonic_ns(),
                                    frame_number=frame.get_frame_number(),
                                    image_rotation_degrees=CAMERA_ROTATION_DEGREES[name],
                                    device_timestamp_ms=frame.get_timestamp(),
                                    timestamp_domain=str(frame.get_frame_timestamp_domain()))
                last[name] = frame.get_frame_number()
                if video is not None:
                    video.capture(name, rgb, received_ns=received, frame_number=last[name])
            time.sleep(.001)

    try:
        if args.hud:
            from force_aware_act.control.hud_telemetry import HudTelemetry
            from force_aware_act.visualization.deployment_hud import HudProcess, read_config
            hud_channel = HudTelemetry()
            hud = HudProcess(hud_channel,read_config(args.hud_config),selected.to_dict(),
                             args.output/'hud',args.hud_port)
            print(f'Force HUD: open {hud.url} on this PC (display only)',flush=True)
        # The expensive initialized model/module graph is collected and frozen
        # before camera startup or ANY robot connection/parameter/mode packet.
        # New runtime objects still use ordinary automatic cyclic collection.
        gc_guard.start()
        serials = {"d455": "261822304024", "d405": "260322275961"}
        for name in adapter.data_config.camera_names:
            if done.is_set() or stop_reason is not None:
                break
            pipeline = rs.pipeline(); config = rs.config(); config.enable_device(serials[name])
            config.enable_stream(rs.stream.color, 640, 480, rs.format.rgb8, 30)
            config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
            profile = pipeline.start(config); pipelines.append((name, pipeline))
            for sensor in profile.get_device().query_sensors():
                if sensor.supports(rs.option.enable_auto_exposure):
                    sensor.set_option(rs.option.enable_auto_exposure, 1)
            done.wait(3)
            frame = pipeline.wait_for_frames(timeout_ms=1500).get_color_frame()
            if not frame or np.asanyarray(frame.get_data()).shape != (480,640,3):
                raise RuntimeError(f"camera {name} has no valid RGB observation before robot startup")
        if done.is_set() or stop_reason is not None:
            return 1
        run_photos['start'] = save_run_camera_photos(
            args.output/'camera_snapshots/start', pipelines, phase='start',
            reason='before_controller_startup', camera_names=selected.config.camera_names)
        if run_photos['start']['status'] != 'saved':
            raise RuntimeError('start camera photos were not saved: '+str(run_photos['start']['metadata']['errors']))
        print('开始照片已保存：'+run_photos['start']['path'], flush=True)
        if record_video and not done.is_set() and stop_reason is None:
            video = VideoRecorder(args.output/'video', selected.config.camera_names)
            video.start()
            print(f'视频录制已开启：{video.directory}', flush=True)
        if done.is_set() or stop_reason is not None:
            return 1
        monitor = CommandProcess(selected, options, args.transport, args.sdk, args.robot_ip, args.output/"controller",
                                 enable_control=True, operator_confirmed_no_contact=True, hud_channel=hud_channel)
        schedule = QuerySchedule(monitor.origin_ns, selected.config)
        for fn in (receive_feedback, receive_cameras):
            thread = threading.Thread(target=guarded, args=(fn,), daemon=True); thread.start(); threads.append(thread)
        first_prediction_ns = None
        with (args.output/"predictions.jsonl").open("w", buffering=262144) as log:
            while not done.is_set() and stop_reason is None and monitor.process.is_alive():
                now = time.monotonic_ns()
                if first_prediction_ns is not None and now-first_prediction_ns >= args.seconds*1e9:
                    request_stop(reason='run_duration_elapsed')
                    break
                if args.prepare_only:
                    if calibrated.is_set() and first_prediction_ns is None:
                        first_prediction_ns = now
                    done.wait(.02)
                    continue
                query_ns = schedule.begin(now)
                try:
                    with lock:
                        anchor_ns = clock.map(query_ns)
                        if (adapter.data_config.uses_wrench_sensor and policy_kind != "act"
                                and (first_sensor_ns is None or
                                     anchor_ns-first_sensor_ns < round(adapter.data_config.history_duration_s*1e9))):
                            raise ObservationUnavailableError("waiting for post-tare sensor history")
                        snapshot = buffer.observation_at(anchor_ns)
                    inputs = adapter.prepare_snapshot(snapshot)
                    started = time.perf_counter_ns()
                    result = adapter.predict_prepared(inputs, contact_latent_mode=args.model_inference['contact_latent_mode'])
                    torch.cuda.synchronize()
                    completed = time.monotonic_ns()
                    elapsed = (time.perf_counter_ns()-started)/1e6
                    predictions += 1; latencies.append(elapsed)
                    if input_recorder.enabled and first_policy_observation is None:
                        first_policy_observation = snapshot
                    if first_prediction_ns is None:
                        first_prediction_ns = completed
                    metadata = {"query_id": predictions, "start_ns": query_ns, "observed_ns": query_ns,
                                "available_ns": completed, "run_id": monitor.run_id}
                    monitor.publish("prediction", actions=result["pred_action"].tolist(), metadata=metadata)
                    published = time.monotonic_ns()
                    prediction_deadline_misses += published >= query_ns+schedule.period_ns
                    log.write(json.dumps({"metadata": metadata, "model_ms": elapsed,
                                          "published_ns": published,
                                          "anchor_to_publish_ms": (published-query_ns)/1e6,
                                          "state_age_ms": (snapshot.anchor_ns-snapshot.state_timestamp_ns)/1e6,
                                          "image_age_ms": [(snapshot.anchor_ns-t)/1e6 for t in snapshot.image_timestamps_ns],
                                          "qpos_rad": snapshot.qpos.tolist(),
                                          "pred_action_rad": result["pred_action"].tolist(),
                                          "predicted_force": force_prediction_record(result)})+"\n")
                    if input_recorder.due(query_ns):
                        with lock:
                            input_recorder.capture(snapshot, query_id=predictions,
                                                   observed_monotonic_ns=query_ns)
                except ObservationUnavailableError:
                    skips += 1
                current = time.monotonic_ns()
                next_query = schedule.finish(current)
                done.wait(max(0, (next_query-time.monotonic_ns())/1e9))
    except Exception as exc:
        errors.append({"worker": "main", "message": str(exc)})
    finally:
        request_stop()
        for thread in threads:
            thread.join(1)
        if monitor is not None:
            try:
                monitor.close()
            except Exception as exc:
                errors.append({"stage": "stop", "message": str(exc)})
        report_path = args.output/"controller/report.json"
        control_report = json.loads(report_path.read_text()) if report_path.exists() else None
        # No camera access or PNG encoding is allowed to precede the stop request
        # and SDK owner's close/feedback confirmation. Receiver threads are joined.
        if any(thread.is_alive() for thread in threads) or (monitor is not None and monitor.process.is_alive()):
            run_photos['end'] = dict(status='skipped', reason='runtime_worker_still_running')
        elif pipelines:
            try:
                reason = ((control_report or {}).get('stop') or {}).get('reason') or stop_reason or 'process_ended'
                run_photos['end'] = save_run_camera_photos(
                    args.output/'camera_snapshots/end', pipelines, phase='end', reason=reason,
                    controller_state=(control_report or {}).get('state'),
                    camera_names=selected.config.camera_names)
                if run_photos['end']['status'] != 'saved':
                    errors.append(dict(stage='end_camera_photos', detail=run_photos['end']))
                else:
                    print('结束照片已保存：'+run_photos['end']['path'], flush=True)
            except Exception as exc:
                run_photos['end'] = dict(status='failed', message=str(exc))
                errors.append(dict(stage='end_camera_photos', message=str(exc)))
        if video is not None:
            try:
                video_report = video.close()
                if video_report['status'] == 'saved':
                    print(f'视频已保存：{video.directory}', flush=True)
                else:
                    print(f"视频录制状态：{video_report['status']}，{video_report.get('error') or video.directory}", flush=True)
            except Exception as exc:
                video_report = dict(status='error', error=str(exc))
                print(f'视频收尾失败：{exc}', flush=True)
        if hud is not None:
            # Give the independent renderer time to display the final state.
            time.sleep(.08)
            hud_report = hud.close()
        gc_guard.close()
        for _, pipeline in reversed(pipelines):
            pipeline.stop()
        for s, handler in old_signals.items():
            signal.signal(s, handler)
        try:
            input_snapshot = save_first_policy_input(args.output, first_policy_observation,
                recording_enabled=input_recorder.enabled, camera_names=selected.config.camera_names)
        except Exception as exc:
            input_snapshot = dict(status='error', message=str(exc))
            errors.append(dict(stage='first_policy_input_snapshot', message=str(exc)))
        recording_report = dict(status='disabled')
        if input_recorder.enabled:
            try:
                if monitor is not None and monitor.process.is_alive():
                    raise RuntimeError('cannot encode recording while control worker is still running')
                print(f'控制已结束，正在保存 {input_recorder.captured_count} 组相机输入……',flush=True)
                recording_report = input_recorder.save(args.output/'policy_inputs',clock_offset_ns=clock.offset_ns)
            except Exception as exc:
                recording_report = dict(status='error',message=str(exc))
                errors.append(dict(stage='policy_input_recording',message=str(exc)))
        report = {"model_kind": policy_kind, "checkpoint_sha256": checkpoint_sha256,
                  "camera_input": camera_input_contract(selected.config.camera_names), "first_policy_input_snapshot": input_snapshot,
                  "input_recording": recording_report, "camera_snapshots": run_photos, "video_recording": video_report,
                  "checkpoint": str(args.checkpoint.resolve()), "model_manifest": manifest,
                  "deployment_configuration": args.deployment_snapshot, "model_inference": args.model_inference,
                  "predictions": predictions, "prepare_only": args.prepare_only,
                  "query_hz": selected.config.query_hz, "execute_hz": selected.config.execute_hz,
                  "query_schedule": schedule.report() if schedule else None,
                  "prediction_deadline_misses": prediction_deadline_misses,
                  "skipped_observations": skips, "errors": errors,
                  "model_ms_p99": float(np.percentile(latencies, 99)) if latencies else None,
                  "realtime_gc": gc_guard.snapshot(),
                  "hud": hud_report,
                  "controller": control_report, "clock_offset_ns": clock.offset_ns,
                  "stop_request_reason": stop_reason,
                  "task_result": {"source": "operator", "status": "unmarked"}
                    if selected.config.goal.kind == "disabled" else None}
        (args.output/"report.json").write_text(json.dumps(report, indent=2)+"\n")
    return int(bool(errors) or not control_report
               or control_report["state"] not in ("STOPPED_HOLDING_LAST_TARGET", "SERVO_OFF_CONFIRMED")
               or control_report["outcome"] == "aborted" or bool(control_report["errors"])
               or control_report["first_safety_fault"] is not None
               or (predictions == 0 and not args.prepare_only) or control_report["calibration"] is None)


def main(argv=None, *, policy_kind="contact", deployment=None):
    args, selected, options = parse_arguments(argv, policy_kind=policy_kind, deployment=deployment)
    if args.model_manifest_data:
        policy_kind = args.model_manifest_data["model_kind"]
    if not args.enable_control:
        preview = describe(selected, options, prepare_only=args.prepare_only, policy_kind=policy_kind,
                           manifest=args.model_manifest_data, input_recording=args.input_recording_options)
        preview['hud'] = {'requested':args.hud,'started':False,'url':f'http://127.0.0.1:{args.hud_port}'}
        preview['video_recording'] = dict(video_plan(args.record_video, selected.config.camera_names), started=False)
        preview['model_inference'] = args.model_inference
        if args.deployment_snapshot:
            preview['deployment_configuration'] = args.deployment_snapshot
        print(json.dumps(preview, indent=2))
        return 0
    print(f'日志目录：{args.output.resolve()}', flush=True)
    return run_live(args, selected, options, policy_kind=policy_kind)


if __name__ == "__main__":
    raise SystemExit(main())
