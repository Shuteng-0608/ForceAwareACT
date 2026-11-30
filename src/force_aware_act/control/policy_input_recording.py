"""Bounded recording of exact policy inputs; encode images only after shutdown.

The observation buffer already owns copies of RGB and qpos. Capture retains
those observations without another image copy. Caller serializes note_state()
and capture() with its existing observation-buffer lock. No SDK/model access.
"""
from collections import deque
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path

import numpy as np

from .camera_input import CAMERA_NAMES, camera_input_contract, save_input_snapshot, validate_camera_names
from .contracts import timestamp, vector


@dataclass(frozen=True)
class InputRecordingOptions:
    enabled: bool = False
    hz: int = 5
    max_samples: int = 256
    near_hole_x_mm: float = 420.0

    def __post_init__(self):
        if type(self.enabled) is not bool:
            raise ValueError('recording.enabled must be a JSON boolean')
        if type(self.hz) is not int or not 1 <= self.hz <= 10:
            raise ValueError('recording.hz must be an integer in 1..10')
        if type(self.max_samples) is not int or not 1 <= self.max_samples <= 512:
            raise ValueError('recording.max_samples must be an integer in 1..512')
        if (isinstance(self.near_hole_x_mm, bool) or not isinstance(self.near_hole_x_mm,(int,float))
                or not math.isfinite(self.near_hole_x_mm)):
            raise ValueError('recording.near_hole_x_mm must be finite')

    @classmethod
    def from_dict(cls, value):
        if not isinstance(value, dict) or set(value)-set(cls.__dataclass_fields__):
            raise ValueError('unknown policy-input recording settings')
        return cls(**value)

    def validate_duration(self, seconds):
        if self.enabled and (isinstance(seconds,bool) or not isinstance(seconds,(int,float))
                             or not math.isfinite(seconds) or seconds <= 0):
            raise ValueError('recording requires a finite positive duration')
        if self.enabled and math.ceil(seconds*self.hz)+1 > self.max_samples:
            raise ValueError('recording capacity is too small for the requested duration/rate')

    def plan(self, camera_names=CAMERA_NAMES):
        names = validate_camera_names(camera_names)
        return dict(asdict(self), image_format='lossless PNG, RGB uint8 [480,640,3]',
            camera_names=list(names), capture='sample successful policy inputs throughout the run',
            write_phase='after controller shutdown; no image encoding or file I/O during execution',
            max_retained_rgb_bytes=self.max_samples*len(names)*480*640*3,
            camera_joint_state_matching='latest causal state at camera host receive timestamp; no hardware synchronization claim',
            near_hole_label='computed after shutdown from measured flange base x; labeling only')


class PolicyInputRecorder:
    CAMERA_STATE_MAX_AGE_NS = 20_000_000

    def __init__(self, options, *, camera_names=CAMERA_NAMES):
        self.options = options
        self.camera_names = validate_camera_names(camera_names)
        self._states = deque(maxlen=256)
        self._samples = []
        self._origin_ns = self._next_ns = self._last_capture_ns = None
        self._last_query_id = None
        self.capacity_skipped = 0

    @property
    def enabled(self):
        return self.options.enabled

    @property
    def captured_count(self):
        return len(self._samples)

    def note_state(self, state_timestamp_ns, available_ns, qpos_rad):
        if not self.enabled:
            return
        state_timestamp_ns, available_ns = timestamp(state_timestamp_ns), timestamp(available_ns)
        if available_ns < state_timestamp_ns or (self._states and state_timestamp_ns <= self._states[-1][0]):
            raise ValueError('recording state timestamps must advance and be available causally')
        q = tuple(vector(qpos_rad, 'recorded measured qpos').tolist())
        self._states.append((state_timestamp_ns, available_ns, q))

    def due(self, observed_monotonic_ns):
        return self.enabled and (self._next_ns is None or observed_monotonic_ns >= self._next_ns)

    def _camera_state(self, image_ns, anchor_ns):
        for ns, available, q in reversed(self._states):
            if ns <= image_ns and available <= anchor_ns:
                if image_ns-ns > self.CAMERA_STATE_MAX_AGE_NS:
                    break
                return dict(valid=True, state_timestamp_ns=ns, available_ns=available,
                    age_at_image_ms=(image_ns-ns)/1e6, qpos_rad=list(q),
                    match='latest joint state received no later than selected image host receive time')
        return dict(valid=False, reason='no causal joint state within 20ms of image receive time')

    def capture(self, observation, *, query_id, observed_monotonic_ns):
        """Retain an already-owned successful input; no FK, encoding or I/O."""
        if not self.enabled:
            return False
        query_id, observed_monotonic_ns = timestamp(query_id), timestamp(observed_monotonic_ns)
        if self._last_capture_ns is not None and (
                observed_monotonic_ns <= self._last_capture_ns or query_id <= self._last_query_id):
            raise ValueError('recorded query IDs and times must advance')
        if not self.due(observed_monotonic_ns):
            return False
        self._next_ns = observed_monotonic_ns + round(1e9/self.options.hz)
        if len(self._samples) >= self.options.max_samples:
            self.capacity_skipped += 1
            return False
        if (len(observation.images) != len(self.camera_names)
                or len(observation.image_timestamps_ns) != len(self.camera_names)):
            raise ValueError('recording requires the selected policy camera inputs')
        anchor = timestamp(observation.anchor_ns)
        state_ns = timestamp(observation.state_timestamp_ns)
        if state_ns > anchor or any(timestamp(t) > anchor for t in observation.image_timestamps_ns):
            raise ValueError('recording input timestamps must not be in the future')
        image_states = {name:self._camera_state(int(ns),anchor)
                        for name,ns in zip(self.camera_names, observation.image_timestamps_ns)}
        if self._origin_ns is None:
            self._origin_ns = observed_monotonic_ns
        self._samples.append((query_id, observed_monotonic_ns, observation, image_states))
        self._last_capture_ns, self._last_query_id = observed_monotonic_ns, query_id
        return True

    def save(self, directory, *, clock_offset_ns):
        """Post-shutdown flush of [samples,cameras,480,640,3] RGB and [samples,7] qpos."""
        if not self.enabled or not self._samples:
            return dict(status='disabled' if not self.enabled else 'no_samples', captured_samples=0)
        from .kinematics import right_flange_transform

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=False)
        manifest = dict(schema_version='deployment_policy_input_sequence_v1', status='saving',
            recording=self.options.plan(self.camera_names), camera_input=camera_input_contract(self.camera_names),
            origin_observed_monotonic_ns=self._origin_ns, clock_offset_ns=int(clock_offset_ns),
            clock_mapping='snapshot timestamps = monotonic timestamps + clock_offset_ns',
            captured_samples=len(self._samples), capacity_skipped=self.capacity_skipped,
            predictions_log='../predictions.jsonl', index_file='index.jsonl',
            qpos_semantics='actual joint feedback used for each successful model input, never commanded/predicted qpos')
        manifest_path = directory/'manifest.json'
        manifest_path.write_text(json.dumps(manifest, indent=2)+'\n')
        near_hole, camera_matches = 0, 0
        with (directory/'index.jsonl').open('w') as index:
            for i, (qid, mono, observation, image_states) in enumerate(self._samples):
                relative = f'frames/{i:04d}_q{qid:06d}'
                result = save_input_snapshot(directory/relative, observation, camera_names=self.camera_names)
                metadata = result['metadata']
                position = right_flange_transform(observation.qpos)[:3,3].tolist()
                is_near = position[0] >= self.options.near_hole_x_mm
                metadata.update(schema_version='deployment_policy_input_sequence_sample_v1',
                    sample_index=i, query_id=qid, observed_monotonic_ns=mono,
                    relative_time_s=(mono-self._origin_ns)/1e9, directory=relative,
                    qpos_deg=np.rad2deg(observation.qpos).tolist(),
                    flange_position_base_mm=position, near_hole=is_near,
                    near_hole_label_source='measured flange FK x >= configured threshold; not insertion verification',
                    image_joint_states=image_states)
                (directory/relative/'metadata.json').write_text(json.dumps(metadata,indent=2,allow_nan=False)+'\n')
                index.write(json.dumps(metadata,allow_nan=False)+'\n')
                near_hole += int(is_near)
                camera_matches += sum(state['valid'] for state in image_states.values())
        manifest.update(status='saved',saved_samples=len(self._samples),near_hole_samples=near_hole,
                        valid_camera_joint_state_matches=camera_matches)
        manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
        return dict(status='saved',path=str(directory.resolve()),captured_samples=len(self._samples),
                    near_hole_samples=near_hole,valid_camera_joint_state_matches=camera_matches,
                    capacity_skipped=self.capacity_skipped)
