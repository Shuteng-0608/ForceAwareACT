"""Optional CPU video writer for RGB frames already acquired by deployment."""

import ctypes
import json
import multiprocessing as mp
from pathlib import Path
from queue import Full
import signal

import numpy as np

from .camera_input import CAMERA_ROTATION_DEGREES, validate_camera_names


VIDEO_FPS = 15
FRAME_SHAPE = (480, 640, 3)
FRAME_BYTES = 480 * 640 * 3
SLOTS_PER_CAMERA = 4


def video_plan(enabled, camera_names):
    return dict(enabled=enabled, fps=VIDEO_FPS, codec='mp4v', frame_shape=list(FRAME_SHAPE),
                files=[f'video/{name}.mp4' for name in camera_names], index='video/frames.jsonl',
                timebase='received_monotonic_ns, same host clock as controller feedback',
                playback='constant FPS per file; the index preserves capture timing and gaps',
                overflow='drop recording frames only')


def _encode(directory, names, frames, slots, incoming, messages, healthy):
    # Ctrl+C stops the controller in the parent. The encoder drains and closes
    # its containers when the parent has finished stopping the hardware.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    buffers = np.frombuffer(frames, np.uint8).reshape((-1, *FRAME_SHAPE))
    writers = {}
    counts = dict.fromkeys(names, 0)
    error = None
    try:
        import cv2

        cv2.setNumThreads(1)
        directory.mkdir(exist_ok=False)
        for name in names:
            writer = cv2.VideoWriter(str(directory / f'{name}.mp4'), cv2.VideoWriter_fourcc(*'mp4v'),
                                     VIDEO_FPS, (FRAME_SHAPE[1], FRAME_SHAPE[0]))
            writers[name] = writer
            if not writer.isOpened():
                raise RuntimeError(f'cannot open MP4 encoder for {name}')
        with (directory / 'frames.jsonl').open('x') as index:
            messages.send({'status': 'ready'})
            while (item := incoming.get()) is not None:
                name, slot, received_ns, frame_number = item
                try:
                    writers[name].write(cv2.cvtColor(buffers[slot], cv2.COLOR_RGB2BGR))
                    index.write(json.dumps(dict(camera=name, video_frame_index=counts[name],
                                                received_monotonic_ns=received_ns, frame_number=frame_number,
                                                rotation_degrees=CAMERA_ROTATION_DEGREES[name])) + '\n')
                    counts[name] += 1
                finally:
                    slots[slot].release()
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
    finally:
        healthy.value = False
        for writer in writers.values():
            writer.release()
        messages.send(dict(status='error' if error else 'saved' if all(counts.values()) else
                           'partial' if any(counts.values()) else 'no_frames', frames_written=counts,
                           error=error))
        messages.close()


class VideoRecorder:
    """Single camera producer, fixed-size shared buffers and one disk writer."""

    def __init__(self, directory, camera_names):
        self.directory = Path(directory)
        self.names = validate_camera_names(camera_names)
        context = mp.get_context('spawn')
        size = len(self.names) * SLOTS_PER_CAMERA
        frames = context.RawArray(ctypes.c_ubyte, size * FRAME_BYTES)
        self._buffers = np.frombuffer(frames, np.uint8).reshape((size, *FRAME_SHAPE))
        self._slots = tuple(context.BoundedSemaphore(1) for _ in range(size))
        # All queued frames own a slot. The extra queue position is for EOS.
        self._queue = context.Queue(maxsize=size + 1)
        self._results, self._writer_pipe = context.Pipe(duplex=False)
        self._healthy = context.RawValue(ctypes.c_bool, False)
        self._worker = context.Process(target=_encode, args=(self.directory, self.names, frames,
            self._slots, self._queue, self._writer_pipe, self._healthy), name='rollout_video', daemon=True)
        self._next_slot = {name: i * SLOTS_PER_CAMERA for i, name in enumerate(self.names)}
        self._next_ns = {}
        self._period_ns = round(1e9 / VIDEO_FPS)
        self._ready = False
        self._report = None
        self.queued = dict.fromkeys(self.names, 0)
        self.dropped = dict.fromkeys(self.names, 0)

    def start(self):
        self._healthy.value = True
        self._worker.start()
        self._writer_pipe.close()
        if not self._results.poll(8):
            raise RuntimeError('video encoder startup timed out')
        try:
            ready = self._results.recv()
        except EOFError as exc:
            raise RuntimeError('video encoder exited during startup') from exc
        if ready['status'] != 'ready':
            self._report = ready
            raise RuntimeError(ready.get('error') or 'video encoder failed to initialize')
        self._ready = True

    def capture(self, name, rgb, *, received_ns, frame_number):
        """Offer an existing RGB frame without waiting for the encoder or disk."""
        if not self._ready or not self._healthy.value:
            return
        due = self._next_ns.get(name, received_ns)
        if received_ns < due:
            return
        self._next_ns[name] = due + ((received_ns - due) // self._period_ns + 1) * self._period_ns
        slot = self._next_slot[name]
        if not self._slots[slot].acquire(False):
            self.dropped[name] += 1
            return
        try:
            np.copyto(self._buffers[slot], rgb)
            self._queue.put_nowait((name, slot, received_ns, frame_number))
        except (Full, OSError, ValueError):
            self._slots[slot].release()
            self.dropped[name] += 1
            return
        base = slot - slot % SLOTS_PER_CAMERA
        self._next_slot[name] = base + ((slot - base + 1) % SLOTS_PER_CAMERA)
        self.queued[name] += 1

    def close(self):
        """Called by the parent after the camera producer and controller stop."""
        if self._report is not None and 'frames_queued' in self._report:
            return self._report
        was_ready = self._ready
        self._ready = False
        result = self._report
        try:
            if self._worker.pid is not None:
                if self._worker.is_alive():
                    if was_ready:
                        try:
                            self._queue.put_nowait(None)
                        except (Full, OSError, ValueError):
                            self._worker.terminate()
                            result = dict(status='error', error='could not signal end of video recording')
                    elif result is None:
                        self._worker.terminate()
                    self._worker.join(6)
                if self._worker.is_alive():
                    self._worker.kill()
                    self._worker.join(1)
                    result = dict(status='error', error='video encoder shutdown timed out')
                elif result is None and self._results.poll():
                    try:
                        result = self._results.recv()
                    except EOFError:
                        pass
        finally:
            self._queue.cancel_join_thread()
            self._queue.close()
            self._results.close()
            self._writer_pipe.close()
        if result is None or result.get('status') == 'ready':
            result = dict(status='error', error='video encoder exited without a final report')
        if result.get('status') == 'saved' and result['frames_written'] != self.queued:
            result.update(status='partial', error='encoded frame count differs from queued frame count')
        self._report = dict(video_plan(True, self.names), **result, directory=str(self.directory),
                            frames_queued=self.queued.copy(), frames_dropped=self.dropped.copy())
        return self._report
