"""Map raw deployment RGB to the orientation used by ROS collection.

The collection launch enables D405 rotation_filter.rotation=180. Apply this
once at raw librealsense reception, before buffering. Recorded dataset images
and RealRobotPolicyAdapter inputs already have policy orientation.
"""
import hashlib
import json
from pathlib import Path
import time

import numpy as np


CAMERA_NAMES = ('d455', 'd405')
CAMERA_ROTATION_DEGREES = {'d455': 0, 'd405': 180}


def validate_camera_names(camera_names):
    """Keep camera identity/order explicit; only supported deployment layouts."""
    if not isinstance(camera_names, (list, tuple)):
        raise ValueError('camera_names must be an ordered list/tuple')
    names = tuple(camera_names)
    if names not in (('d455',), CAMERA_NAMES):
        raise ValueError('deployment cameras must be d455 alone or ordered d455/d405')
    return names


def camera_input_contract(camera_names=CAMERA_NAMES):
    names = validate_camera_names(camera_names)
    return dict(schema_version='deployment_camera_input_v1', camera_names=list(names),
                source='librealsense color rgb8', color_order='RGB', image_shape=[480, 640, 3],
                rotation_degrees={name: CAMERA_ROTATION_DEGREES[name] for name in names},
                applied_at='raw reception before observation buffer',
                reference='dual_realsense_launch/launch/dual_rs.launch.py D405 rotation_filter.rotation=180')


def _rgb(value):
    image = np.asarray(value)
    if image.shape != (480, 640, 3) or image.dtype != np.uint8:
        raise ValueError('deployment camera RGB must be uint8 [480,640,3]')
    return image


def prepare_camera_rgb(camera_name, raw_rgb):
    """Return an owned contiguous RGB image in collection/model orientation."""
    if camera_name not in CAMERA_ROTATION_DEGREES:
        raise ValueError(f'unknown deployment camera: {camera_name}')
    image = _rgb(raw_rgb)
    if CAMERA_ROTATION_DEGREES[camera_name] == 180:
        image = image[::-1, ::-1, :]
    return np.array(image, copy=True, order='C')


def save_run_camera_photos(directory, pipelines, *, phase, reason, camera_names=CAMERA_NAMES,
                           controller_state=None):
    """Read fresh RGB after draining queues, outside the active control loop.

    The caller owns all pipelines exclusively and must finish its stop handling
    before requesting end photos. Camera exposures are independently timed.
    """
    from PIL import Image

    names = validate_camera_names(camera_names)
    if phase not in ('start', 'end'):
        raise ValueError('camera photo phase must be start or end')
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    requested_ns, requested_unix_ns = time.monotonic_ns(), time.time_ns()
    sources = dict(pipelines)
    entries, errors, drained_numbers = {}, [], {}
    # Drain both queues first, so the second camera cannot use a frame left in
    # its queue while waiting for the first camera's exposure.
    for name in names:
        try:
            for _ in range(32):
                frames = sources[name].poll_for_frames()
                if not frames:
                    break
                frame = frames.get_color_frame()
                if frame:
                    drained_numbers[name] = frame.get_frame_number()
            else:
                raise RuntimeError('camera queue did not drain within 32 polls')
        except Exception as exc:
            errors.append(dict(camera=name, stage='drain', message=str(exc)))
    failed = {e['camera'] for e in errors}
    for name in names:
        if name in failed:
            continue
        try:
            frames = sources[name].wait_for_frames(timeout_ms=1500)
            frame = frames.get_color_frame()
            received_ns, received_unix_ns = time.monotonic_ns(), time.time_ns()
            if not frame:
                raise RuntimeError('no fresh color frame')
            number = frame.get_frame_number()
            if number <= drained_numbers.get(name, -1):
                raise RuntimeError('camera returned a previously queued color frame')
            rgb = prepare_camera_rgb(name, np.asanyarray(frame.get_data()))
            filename = name + '_rgb.png'
            Image.fromarray(rgb).save(directory / filename)
            entries[name] = dict(file=filename, received_monotonic_ns=received_ns,
                received_unix_ns=received_unix_ns, frame_number=int(number),
                device_timestamp_ms=float(frame.get_timestamp()),
                timestamp_domain=str(frame.get_frame_timestamp_domain()),
                rotation_degrees=CAMERA_ROTATION_DEGREES[name])
        except Exception as exc:
            errors.append(dict(camera=name, stage='capture_or_save', message=str(exc)))
    times = [e['received_monotonic_ns'] for e in entries.values()]
    status = 'saved' if len(entries) == len(names) else 'partial' if entries else 'failed'
    metadata = dict(schema_version='deployment_run_camera_photos_v1', phase=phase,
        reason=reason, controller_state=controller_state, status=status,
        requested_monotonic_ns=requested_ns, requested_unix_ns=requested_unix_ns,
        camera_input=camera_input_contract(names), images=entries, errors=errors,
        inter_camera_receive_skew_ms=(max(times)-min(times))/1e6 if times else None,
        image_semantics='fresh post-drain RGB; policy orientation; independent camera exposures')
    (directory / 'metadata.json').write_text(json.dumps(metadata, indent=2, allow_nan=False) + '\n')
    return dict(status=status, path=str(directory.resolve()), metadata=metadata)


def save_input_snapshot(directory, observation, *, camera_names=CAMERA_NAMES):
    """Save already-oriented first policy input after real-time execution ends.

    Retain the observation reference during execution; defer image encoding and
    all filesystem writes to shutdown. Never rotate this observation again.
    """
    from PIL import Image

    names = validate_camera_names(camera_names)
    if len(observation.images) != len(names) or len(observation.image_timestamps_ns) != len(names):
        raise ValueError('first policy input must match selected camera images and timestamps')
    images = [_rgb(value) for value in observation.images]
    qpos = np.asarray(observation.qpos)
    if qpos.shape != (7,) or not np.isfinite(qpos).all():
        raise ValueError('first policy input requires seven finite joint angles')
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    entries = {}
    for name, image, stamp in zip(names, images, observation.image_timestamps_ns):
        filename = name + '_rgb.png'
        Image.fromarray(image).save(directory / filename)
        entries[name] = dict(file=filename, timestamp_ns=int(stamp),
                             age_ms=(int(observation.anchor_ns)-int(stamp))/1e6,
                             rgb_sha256=hashlib.sha256(image.tobytes()).hexdigest())
    metadata = dict(schema_version='deployment_first_policy_input_v1',
        anchor_ns=int(observation.anchor_ns), qpos_rad=qpos.tolist(),
        state_timestamp_ns=int(observation.state_timestamp_ns),
        state_age_ms=(int(observation.anchor_ns)-int(observation.state_timestamp_ns))/1e6,
        camera_input=camera_input_contract(names), images=entries,
        image_semantics='exact RGB uint8 selected for first successful model prediction; orientation already applied')
    (directory / 'metadata.json').write_text(json.dumps(metadata, indent=2, allow_nan=False) + '\n')
    return dict(status='saved', path=str(directory.resolve()), metadata=metadata)
