"""Resolve model-independent robot settings without importing device libraries."""
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import re

from .command_session import SessionOptions
from .contracts import Goal, ShadowConfig, vector
from .deployment_model import validate_manifest, validate_action_horizon, resolve_prediction_age_ms, manifest_camera_names
from .goal_selection import GoalSelection
from .policy_input_recording import InputRecordingOptions


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_REGISTRY = ROOT / "configs/deployment/models/registry.json"


def _read(path):
    raw = path.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def _path(parent, value):
    if not isinstance(value, str) or not value:
        raise ValueError("configuration path must be a nonempty string")
    return (parent / Path(value).expanduser()).resolve()


def _keys(value, expected, label):
    if not isinstance(value, dict) or set(value) != set(expected):
        raise ValueError(f"{label} requires exactly: {', '.join(expected)}")


def _settings(value):
    """Ignore only the explicit JSON documentation field; retain typo checks."""
    if not isinstance(value, dict):
        raise ValueError('settings must be a JSON object')
    return {key: item for key, item in value.items() if key != '_comments'}


def _select_checkpoint(entry, selection):
    """Select a registered weight/manifest pair without changing inference or robot settings."""
    if selection not in ('action', 'force', 'moment'):
        raise ValueError('checkpoint_selection must be action, force or moment')
    resolved = dict(entry)
    alternatives = _settings(resolved.pop('checkpoints', {}))
    _keys(resolved, ('manifest', 'checkpoint', 'inference'), 'model registry entry')
    if set(alternatives) - {'force', 'moment'}:
        raise ValueError('checkpoint alternatives may only contain force and moment')
    for candidate in alternatives.values():
        _keys(_settings(candidate), ('manifest', 'checkpoint'), 'checkpoint alternative')
    available = ['action', *[key for key in ('force', 'moment') if key in alternatives]]
    if selection != 'action':
        if selection not in alternatives:
            raise ValueError(f'checkpoint selection {selection} is not registered for this model; '
                             f"available: {', '.join(available)}")
        resolved.update(_settings(alternatives[selection]))
    return resolved, available


@dataclass(frozen=True)
class DeploymentConfig:
    path: Path
    selection: GoalSelection
    options: SessionOptions
    model_name: str
    policy_kind: str
    checkpoint: Path
    model_manifest_path: Path
    model_manifest_json: str
    inference_json: str
    sdk: Path
    transport: Path
    robot_ip: str
    hud_config: Path
    hud_enabled: bool
    hud_port: int
    seconds: float
    max_seconds: float
    reports_dir: Path
    snapshot_json: str
    recording_json: str = '{}'
    checkpoint_selection: str = 'action'

    def snapshot(self):
        return json.loads(self.snapshot_json)


def load_deployment_config(path, model_name, *, registry_path=DEFAULT_REGISTRY, goal_id=None,
                           query_hz=None, aggregation=None, official_decay=None, decay_ms=None,
                           checkpoint_selection=None):
    """Resolve per-run execution overrides without writing shared settings.

    A model selects its inference metadata, never robot gains or safety limits.
    Decay parameters only affect the matching aggregation mode, as in the file.
    """
    path = Path(path).resolve()
    original_config, config_hash = _read(path)
    config = _settings(original_config)
    task_id = config.pop('task_id', None)
    if task_id is not None and (not isinstance(task_id, str)
                               or re.fullmatch(r'[A-Za-z0-9_-]{1,64}', task_id) is None):
        raise ValueError('task_id must contain only letters, digits, underscores or hyphens')
    recording = InputRecordingOptions.from_dict(_settings(config.pop('recording', {})))
    completion = _settings(config.pop('completion', {'mode': 'sphere'}))
    _keys(completion, ('mode',), 'completion')
    if completion['mode'] not in ('sphere', 'manual'):
        raise ValueError('completion mode must be sphere or manual')
    manual = completion['mode'] == 'manual'
    for section in ('goals', 'robot', 'controller', 'execution', 'limits', 'session', 'hud', 'run'):
        if section in config:
            config[section] = _settings(config[section])
    required = ("schema_version", "name", "robot", "controller", "execution",
                "limits", "session", "hud", "run")
    _keys(config, required if manual else (*required, "goal_id", "goals"), "deployment config")
    if config["schema_version"] != "robot_deployment_session_v1":
        raise ValueError("unsupported deployment configuration")
    if not isinstance(config['name'], str) or not config['name']:
        raise ValueError('deployment name must be a nonempty string')
    parent = path.parent
    registry_path = Path(registry_path).resolve()
    registry, registry_hash = _read(registry_path)
    if registry.get('schema_version') != 'deployment_model_registry_v1':
        raise ValueError('unsupported model registry')
    if not isinstance(model_name, str) or re.fullmatch(r'[A-Za-z0-9_-]{1,64}', model_name) is None:
        raise ValueError('model name must contain only letters, digits, underscores or hyphens')
    if model_name not in registry['models']:
        raise ValueError(f"unknown model {model_name}; available: {', '.join(registry['models'])}")
    registered_entry = _settings(registry['models'][model_name])
    selected_checkpoint = 'action' if checkpoint_selection is None else checkpoint_selection
    entry, available_checkpoints = _select_checkpoint(registered_entry, selected_checkpoint)
    inference = _settings(entry['inference'])
    _keys(inference, ('contact_latent_mode', 'deterministic_prior'), 'model inference')
    if inference['contact_latent_mode'] not in ('zero', 'prior') or inference['deterministic_prior'] is not True:
        raise ValueError('require zero/prior latent mode and deterministic prior mean')
    manifest_path = _path(registry_path.parent, entry['manifest'])
    manifest, manifest_hash = _read(manifest_path)
    validate_manifest(manifest)
    model_task_id = manifest.get('deployment_task_id')
    if task_id != model_task_id:
        raise ValueError(f'deployment task mismatch: configuration={task_id!r}, model={model_task_id!r}; '
                         'select the matching task configuration and model')
    kind = manifest['model_kind']
    if selected_checkpoint != 'action':
        base_manifest, _ = _read(_path(registry_path.parent, registered_entry['manifest']))
        validate_manifest(base_manifest)
        if kind == 'act' or base_manifest['model_kind'] == 'act':
            raise ValueError('ACT has no force/moment checkpoint selection')
        if manifest.get('checkpoint_selection') != selected_checkpoint:
            raise ValueError('checkpoint selection differs from its manifest')
        for key in ('model_kind', 'data_contract', 'action_chunk_len', 'force_dim',
                    'force_frame', 'force_representation', 'model_config', 'deployment_task_id'):
            if manifest.get(key) != base_manifest.get(key):
                raise ValueError(f'checkpoint alternative {key} differs from the registered model')
    if kind != 'contact' and inference['contact_latent_mode'] != 'zero':
        raise ValueError('prior mode is only supported by Contact models')
    horizon = validate_action_horizon(manifest.get('action_chunk_len'), kind)
    if manifest.get('force_frame') != 'right_ft_measurement':
        raise ValueError('model requires a compatible right_ft_measurement contract')
    checkpoint = _path(registry_path.parent, entry['checkpoint'])

    if manual:
        if goal_id is not None:
            raise ValueError('manual completion does not accept --goal-id')
        goal_payload = asdict(Goal(goal_id='manual', provenance='operator_judgement'))
        goal_path, goal_hash = None, None
    else:
        if not isinstance(config['goals'], dict):
            raise ValueError('goals must map explicit hole IDs to goal files')
        goal_id = goal_id or config['goal_id']
        if goal_id not in config['goals']:
            raise ValueError(f'unknown goal-id {goal_id}; no fallback is allowed')
        goal_path = _path(parent, config['goals'][goal_id])
        goal_payload, goal_hash = _read(goal_path)
        goal = Goal(**goal_payload)
        if (goal.goal_id != goal_id or goal.kind != 'sphere'
                or goal.pose_source != 'm6_ccs40_right_flange_fk'
                or not goal.coarse_completion_accepted):
            raise ValueError('selected hole requires the matching accepted FK sphere')
    controller = config['controller']
    _keys(controller, ('right_joint_stiffness', 'right_joint_damping',
                       'velocity_ratio_percent', 'acceleration_ratio_percent'), 'controller')
    stiffness = vector(controller['right_joint_stiffness'], 'right_joint_stiffness', positive=True)
    damping = vector(controller['right_joint_damping'], 'right_joint_damping', positive=True)
    for key in ('velocity_ratio_percent', 'acceleration_ratio_percent'):
        if type(controller[key]) is not int or not 1 <= controller[key] <= 100:
            raise ValueError(f'{key} must be an integer in 1..100')
    baseline = dict(schema_version='controller_baseline_reference_v1',
                    profile_id=config['name'], arm='right', control_mode='joint_impedance',
                    velocity_ratio_percent=controller['velocity_ratio_percent'],
                    acceleration_ratio_percent=controller['acceleration_ratio_percent'],
                    joint_stiffness_nm_per_degree=stiffness.tolist(),
                    joint_damping_ratio=damping.tolist(),
                    apply_on_load=False, allow_motion=False,
                    controller_readback_verified=False, require_readback_before_any_future_motion=True)
    execution = dict(config['execution'])
    overrides = {key:value for key,value in (
        ('query_hz',query_hz), ('aggregation',aggregation),
        ('official_decay',official_decay), ('decay_ms',decay_ms)) if value is not None}
    if query_hz is not None:
        if type(query_hz) is not int or query_hz not in (50,100):
            raise ValueError('query_hz override must be 50 or 100')
    if aggregation is not None and aggregation not in ('recency','official','newest'):
        raise ValueError('aggregation override must be recency, official or newest')
    for key,value in (('official_decay',official_decay), ('decay_ms',decay_ms)):
        if value is None:
            continue
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value):
            raise ValueError(f'{key} override must be a finite number')
        if key == 'decay_ms' and value <= 0:
            raise ValueError('decay_ms override must be positive')
    execution.update(overrides)
    reserved = {'limits', 'goal', 'action_chunk_len', 'camera_names', 'allow_motion', 'mode', 'schema_version'}
    if reserved.intersection(execution):
        raise ValueError('execution must not override goal/limits/model horizon or mode')
    shadow = ShadowConfig.from_dict(dict(execution, limits=config['limits'], goal=goal_payload,
        action_chunk_len=horizon, camera_names=manifest_camera_names(manifest),
        max_prediction_age_ms=resolve_prediction_age_ms(execution['max_prediction_age_ms'], horizon)))
    shadow.validate_query_model(kind)
    if shadow.limits.motion_guard != 'step_reject' or shadow.limits.missing():
        raise ValueError('complete step-only protection settings are required')
    baseline_json = json.dumps(baseline, sort_keys=True)
    selection = GoalSelection(shadow, config['name'], path, goal_path, config_hash,
        goal_hash, config_hash, baseline_json, hashlib.sha256(baseline_json.encode()).hexdigest(),
        selection_method='manual_completion' if manual else 'deployment_session')

    session = dict(config['session'])
    for key in ('ft_calibration_file', 'ft_compensation_library'):
        if session.get(key):
            session[key] = str(_path(parent, session[key]))
    options = SessionOptions(**session)
    if not options.ft_calibration_file or options.ft_force_hard_n is None or options.ft_torque_hard_nm is None:
        raise ValueError('sensor deployment requires compensation and six-axis protection')
    if not options.servo_off_on_fault or not options.servo_off_after_standstill:
        raise ValueError('sensor deployment requires protective and normal servo-off policies')
    robot = config['robot']
    _keys(robot, ('ip', 'sdk', 'transport'), 'robot')
    if not isinstance(robot['ip'], str) or not robot['ip']:
        raise ValueError('robot IP must be a nonempty string')
    hud = config['hud']
    _keys(hud, ('enabled', 'config', 'port'), 'HUD')
    if type(hud['enabled']) is not bool or type(hud['port']) is not int or not 1 <= hud['port'] <= 65535:
        raise ValueError('invalid HUD enabled flag or port')
    hud_path = _path(parent, hud['config'])
    hud_payload, hud_hash = _read(hud_path)
    if hud_payload.get('schema_version') != 'deployment_force_hud_v1' or hud_payload.get('source_kind') != 'right_ft_sensor':
        raise ValueError('sensor deployment requires a compatible sensor HUD config')
    run = config['run']
    _keys(run, ('seconds', 'max_seconds', 'reports_dir'), 'run')
    if any(isinstance(run[k], bool) or not math.isfinite(run[k]) for k in ('seconds', 'max_seconds')):
        raise ValueError('run durations must be finite numbers')
    if not 0 < run['seconds'] <= run['max_seconds'] <= 180:
        raise ValueError('require 0 < seconds <= max_seconds <= 180')
    recording.validate_duration(run['seconds'])
    if checkpoint_selection is not None:
        overrides['checkpoint_selection'] = selected_checkpoint
    snapshot = dict(schema_version='resolved_robot_deployment_v1',
        task_id=task_id,
        config_path=str(path), config_sha256=config_hash, configuration=original_config,
        model_name=model_name, model_kind=kind, model_entry=entry,
        registered_model_entry=registered_entry,
        checkpoint_selection=selected_checkpoint, checkpoint=str(checkpoint),
        available_checkpoint_selections=available_checkpoints,
        model_manifest=manifest, model_inference=inference,
        registry_path=str(registry_path), registry_sha256=registry_hash,
        model_manifest_path=str(manifest_path), model_manifest_sha256=manifest_hash,
        completion=completion, goal_path=str(goal_path) if goal_path else None,
        goal_sha256=goal_hash, goal=goal_payload,
        controller=baseline, execution=shadow.to_dict(), session=asdict(options),
        input_recording=recording.plan(shadow.camera_names),
        overrides=overrides,
        hud_config=hud_payload, hud_config_sha256=hud_hash,
        robot={**robot, 'sdk':str(_path(parent, robot['sdk'])),
               'transport':str(_path(parent, robot['transport']))})
    return DeploymentConfig(path, selection, options, model_name, kind, checkpoint,
        manifest_path, json.dumps(manifest), json.dumps(inference),
        _path(parent, robot['sdk']), _path(parent, robot['transport']), robot['ip'],
        hud_path, hud['enabled'], hud['port'], run['seconds'], run['max_seconds'],
        _path(parent, run['reports_dir']), json.dumps(snapshot), json.dumps(asdict(recording)),
        selected_checkpoint)
