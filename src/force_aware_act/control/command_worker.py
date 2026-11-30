"""CPU process owning feedback, supervision and the SDK command connection."""
from dataclasses import asdict
import json
import multiprocessing as mp
from pathlib import Path
import queue
import signal
import time
import uuid

from .command_session import CommandSession, SessionOptions
from .contracts import PERIOD_NS


STOP_REASONS = (None, 'operator_or_parent_stop', 'operator_interrupt', 'run_duration_elapsed', 'parent_stop')


def request_process_stop(reason_code, reason='operator_or_parent_stop'):
    """Latch the first request independently of the prediction queue."""
    if reason_code.value == 0:
        reason_code.value = STOP_REASONS.index(reason)


def install_worker_stop_handlers(reason_code):
    # The SDK owner must finish its state machine when the terminal signals the
    # entire process group. The signal handler only writes a shared integer,
    # avoiding Event/queue locks that a signal could interrupt in this process.
    def stop(*_):
        request_process_stop(reason_code, 'operator_interrupt')
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, stop)


def run_loop(session, transport, inbox, feedback_out, stop_event, overflow, output, hud_channel=None, stop_reason=None):
    """Used by the hardware worker and nominal offline tests; no CUDA here."""
    output = Path(output)
    errors = []
    next_read = time.monotonic_ns()
    next_tick = session.origin_ns + ((next_read-session.origin_ns)//PERIOD_NS+1)*PERIOD_NS
    last_frame = None
    hud_next_ns, hud_dropped, hud_errors = 0, 0, 0
    hud_record = None
    if hud_channel is not None:
        from .hud_telemetry import session_snapshot
    try:
        with (output/"events.jsonl").open("w", buffering=262144) as events, \
             (output/"execution.jsonl").open("w", buffering=262144) as ticks:
            while not session.terminal:
                now = time.monotonic_ns()
                if stop_reason is not None and stop_reason.value:
                    session.stop(STOP_REASONS[stop_reason.value], now)
                elif stop_event.is_set():
                    session.stop("operator_or_parent_stop", now)
                if overflow.is_set():
                    session.stop("ipc_overflow", now)
                # Stop and direct fresh feedback take priority over prediction backlog.
                if now >= next_read:
                    record = transport.read()
                    hud_record = record
                    received = record["received_monotonic_ns"]
                    if record["frame_serial"] != last_frame:
                        last_frame = record["frame_serial"]
                        session.feedback(record, time.monotonic_ns())
                        events.write(json.dumps({"kind": "feedback", "value": record})+"\n")
                        if session.bias is not None and not session.stop_request:
                            corrected = session.as_feedback(record)
                            try:
                                feedback_out.put_nowait({"record": record, "feedback": asdict(corrected)})
                            except queue.Full:
                                overflow.set(); session.stop("feedback_ipc_overflow", time.monotonic_ns())
                    next_read = max(next_read+3_333_333, time.monotonic_ns()+1)
                for _ in range(32):
                    if session.stop_request:
                        break
                    try:
                        message = inbox.get_nowait()
                    except queue.Empty:
                        break
                    now = time.monotonic_ns()
                    events.write(json.dumps({**message, "consumed_ns": now})+"\n")
                    if message["kind"] == "camera":
                        session.camera(message["name"], message["received_ns"], now)
                    elif message["kind"] == "prediction":
                        session.prediction(message["actions"], **message["metadata"], now_ns=now)
                    else:
                        session.stop("unknown_input_event", now)
                now = time.monotonic_ns()
                session.poll(now)
                if now >= next_tick:
                    row = session.tick(next_tick, now)
                    if row:
                        ticks.write(json.dumps(row)+"\n")
                    # No back-to-back catch-up targets. A late running tick trips the core.
                    next_tick = session.origin_ns + ((time.monotonic_ns()-session.origin_ns)//PERIOD_NS+1)*PERIOD_NS
                # Optional display work is after safety/control evaluation. Never
                # wait on the reader, compute FK/SVD or enqueue a display backlog.
                if hud_channel is not None and now >= hud_next_ns:
                    try:
                        if not hud_channel.publish(session_snapshot(session, hud_record, now)):
                            hud_dropped += 1
                    except Exception:
                        hud_errors += 1  # A display issue cannot alter send/stop decisions.
                    hud_next_ns = now+(10_000_000 if session.sensor_ft is not None else 33_333_333)
                time.sleep(max(0., min(.001, (next_read-time.monotonic_ns())/1e9)))
    except BaseException as exc:
        errors.append({"type": type(exc).__name__, "message": str(exc)})
        session.stop("worker_exception", time.monotonic_ns())
        # No new command is attempted on exception; do not claim a confirmed stop.
    finally:
        if hud_channel is not None:
            try:
                hud_channel.publish(session_snapshot(session, hud_record, time.monotonic_ns()))
            except Exception:
                hud_errors += 1
        transport.revoke_targets()
        try:
            transport.close()
        except Exception as exc:
            errors.append({"stage": "release", "message": str(exc)})
        report = session.report()
        report["errors"] = errors
        if hud_channel is not None:
            report['hud_telemetry'] = {'dropped_snapshots':hud_dropped,'publish_errors':hud_errors,
                                     'reader_can_block_control':False}
        (output/"report.json").write_text(json.dumps(report, indent=2)+"\n")
        if session.sensor_ft is not None:
            session.sensor_ft.close()
    return report


def _worker(selection, options, shim, sdk, address, origin_ns, run_id,
            inbox, feedback_out, stop_event, overflow, output, hud_channel, stop_reason):
    install_worker_stop_handlers(stop_reason)
    # Imported only in the explicitly enabled child, never in the default CLI.
    from .sdk_transport import RightArmTransport
    transport = None
    sensor = None
    try:
        if options.ft_calibration_file:
            from .sensor_ft import SensorFT
            sensor = SensorFT(options.ft_calibration_file, options.ft_compensation_library,
                              window_s=options.ft_tare_window_s)
        transport = RightArmTransport(shim, sdk, options, enable_control=True)
        session = CommandSession(selection, options, transport, run_id=run_id, origin_ns=origin_ns,
                                 enable_control=True, operator_confirmed_no_contact=True,
                                 sensor_ft=sensor, output=output)
        transport.open(address)
        run_loop(session, transport, inbox, feedback_out, stop_event, overflow, output, hud_channel, stop_reason)
    except BaseException as exc:
        if sensor is not None:
            sensor.close()
        if transport is not None:
            transport.revoke_targets()
            transport.close()
        (Path(output)/"startup_error.json").write_text(json.dumps({"error": str(exc), "physical_stop_confirmed": False})+"\n")
        raise


class CommandProcess:
    def __init__(self, selection, options, shim, sdk, address, output, *,
                 enable_control=False, operator_confirmed_no_contact=False, hud_channel=None):
        if not (enable_control is True and options.allow_hardware is True and operator_confirmed_no_contact is True):
            raise ValueError("command process requires explicit control/no-contact authorization and enabled config")
        output = Path(output); output.mkdir(parents=True, exist_ok=False)
        self.options = options
        self.origin_ns, self.run_id = time.monotonic_ns(), str(uuid.uuid4())
        context = mp.get_context("spawn")
        self.inbox, self.feedback_out = context.Queue(128), context.Queue(256)
        self.stop_event, self.overflow = context.Event(), context.Event()
        self.stop_reason = context.RawValue("i", 0)
        self.process = context.Process(target=_worker, args=(selection, options, str(shim), str(sdk), address,
            self.origin_ns, self.run_id, self.inbox, self.feedback_out, self.stop_event, self.overflow, str(output), hud_channel, self.stop_reason))
        self.process.start()

    def publish(self, kind, **payload):
        if self.stop_reason.value or self.stop_event.is_set():
            return
        if not self.process.is_alive():
            raise RuntimeError("command worker exited; no automatic restart")
        try:
            self.inbox.put_nowait({"kind": kind, **payload})
        except queue.Full:
            self.overflow.set()
            raise RuntimeError("command input queue full; send permission revoked")

    def stop(self, reason='operator_or_parent_stop'):
        request_process_stop(self.stop_reason, reason)

    def close(self):
        self.stop()
        self.process.join(self.options.stop_observe_timeout_s+3)
        if self.process.is_alive():
            # Do not kill a connection owner while implying that this stops a robot.
            raise RuntimeError("SDK worker did not exit; physical stop unconfirmed; local operator must intervene")
        for q in (self.inbox, self.feedback_out):
            q.cancel_join_thread(); q.close()
        if self.process.exitcode:
            raise RuntimeError(f"command worker failed: {self.process.exitcode}")
