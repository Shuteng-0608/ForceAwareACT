"""Explicit checkpoint contract for sensor models; no hardware imports."""
import hashlib
import json
import math
from pathlib import Path

from .camera_input import validate_camera_names


def checkpoint_digest(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def validate_action_horizon(chunk_len, model_kind):
    # Contact's action horizon is independent of its shorter force forecast.
    maximum = 200 if model_kind in ('act', 'contact') else 100
    if type(chunk_len) is not int or not 2 <= chunk_len <= maximum:
        raise ValueError(f'{model_kind} action horizon must be 2..{maximum}')
    return chunk_len


def resolve_prediction_age_ms(value, chunk_len):
    """Resolve the shared expiry policy before building numeric runtime contracts."""
    validate_action_horizon(chunk_len, 'act')
    horizon_ms = chunk_len * 10.0  # Deployment action samples remain at 100 Hz.
    if value == 'action_horizon':
        return horizon_ms
    if (type(value) not in (int, float) or not math.isfinite(value) or value <= 0):
        raise ValueError('max_prediction_age_ms must be action_horizon or a positive finite number')
    return min(value, horizon_ms)


def adapter_contract(adapter):
    config = adapter.data_config
    if not config.uses_wrench_sensor:
        raise ValueError('sensor deployment requires a sensor-force training contract')
    validate_camera_names(config.camera_names)
    if config.action_rate_hz != 100:
        raise ValueError('sensor deployment requires 100 Hz actions')
    if config.wrench_frame != 'right_ft_measurement':
        raise ValueError('sensor deployment requires right_ft_measurement frame')
    validate_action_horizon(adapter.model.config.chunk_len, adapter.model_kind)
    return dict(model_kind=adapter.model_kind, force_representation=config.force_representation,
                force_dim=config.force_dim, force_frame=config.wrench_frame,
                action_chunk_len=adapter.model.config.chunk_len, data_contract=json.loads(json.dumps(config.contract_dict())))


def manifest_camera_names(manifest):
    """Derive required cameras from the checkpoint contract, never robot settings."""
    contract = manifest['data_contract']
    names = validate_camera_names(contract['camera_names'])
    if 'config' in contract and validate_camera_names(contract['config']['camera_names']) != names:
        raise ValueError('model manifest camera order differs within its data contract')
    return names


def force_prediction_record(outputs):
    """Serialize already denormalized model forecasts for diagnostics only."""
    keys = ('pred_force', 'pred_force_highrate', 'pred_force_timestamps_ns',
            'pred_force_highrate_timestamps_ns')
    return {key:outputs[key].tolist() for key in keys if key in outputs}


def validate_manifest(manifest):
    if manifest.get('schema_version') != 'sensor_deployment_model_v1':
        raise ValueError('unsupported sensor model manifest')
    if manifest.get('model_kind') not in ('contact', 'motion', 'dual-zero', 'act'):
        raise ValueError('unsupported sensor model kind')
    digest = manifest.get('checkpoint_sha256', '')
    if len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
        raise ValueError('invalid checkpoint digest')
    manifest_camera_names(manifest)
    return manifest
