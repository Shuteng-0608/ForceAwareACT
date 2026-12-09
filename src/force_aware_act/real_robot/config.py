"""Versioned sampling contract for untouched asynchronous right-arm recordings."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from numbers import Real


RAW_SCHEMA_VERSION = "real_robot_right_arm_raw_v2"
EXTERNAL_TORQUE_TOPIC = "/tianji_marvin_teleop_bridge/estimated_joint_disturbance"
EXTERNAL_TORQUE_FIELD = "effort"
WRENCH_SCHEMA_VERSION = "real_robot_right_arm_raw_v3"
WRENCH_TOPIC = "/io_teleop/right/ft_sensor"
WRENCH_AXES = ("Fx", "Fy", "Fz", "Tx", "Ty", "Tz")
WRENCH_UNITS = ("N", "N", "N", "N*m", "N*m", "N*m")
FORCE_NORMALIZATION_MODES = ("per_axis_zscore", "role_zero_preserving_isotropic")
FUTURE_FORCE_TARGET_MODES = ("endpoint", "interval_mean")
LEGACY_REAL_ROBOT_SAMPLING_VERSION = "right_arm_available_clock_100hz_torque300hz_v1"
REAL_ROBOT_SAMPLING_VERSION = "right_arm_available_clock_100hz_torque300hz_phase_v2"
INDEPENDENT_HISTORY_SAMPLING_VERSION = "right_arm_available_clock_100hz_torque300hz_history_v3"


@dataclass(frozen=True)
class RealRobotDataConfig:
    timestamp_key: str = "log_ns"
    action_rate_hz: int = 100
    action_grid_phase_mode: str = "circular_mean_initial_window"
    action_grid_phase_window_s: float = 2.0
    torque_rate_hz: int = 300
    history_duration_s: float = 0.2
    camera_names: tuple[str, ...] = ("d455", "d405")
    joint_names: tuple[str, ...] = tuple(f"Joint{i}_R" for i in range(1, 8))
    image_height: int = 480
    image_width: int = 640
    state_max_age_ms: float = 20.0
    camera_max_age_ms: float = 100.0
    action_match_tolerance_ms: float = 5.0
    torque_match_tolerance_ms: float = 1.666666
    max_samples_per_interval: int = 8
    # None retains the original action-period grouping and shared capacity.
    history_interval_ms: int | None = None
    history_max_samples_per_interval: int | None = None
    # Future force grouping is independent of the action and history periods.
    future_force_interval_ms: int | None = None
    future_force_max_samples_per_interval: int | None = None
    force_representation: str = "joint_torque7"
    wrench_component_units: tuple[str, ...] | None = None
    wrench_frame: str | None = None
    force_std_floor: tuple[float, ...] | None = None
    # Physical units, inclusive +/- threshold. None preserves old checkpoints.
    force_deadband_thresholds: tuple[float, ...] | None = None
    # None preserves old per-axis z-score checkpoints verbatim.
    force_normalization_mode: str | None = None
    # None preserves legacy endpoint targets; "interval_mean" uses coarse block means.
    future_force_target_mode: str | None = None

    def __post_init__(self):
        if self.force_representation not in {"joint_torque7", "flange_force3", "end_effector_wrench6", "end_effector_force3"}:
            raise ValueError("unsupported force_representation")
        if self.force_normalization_mode is not None:
            if self.force_normalization_mode not in FORCE_NORMALIZATION_MODES:
                raise ValueError(f"force_normalization_mode must be one of {FORCE_NORMALIZATION_MODES!r}")
            if self.force_normalization_mode == "role_zero_preserving_isotropic" and self.force_representation != "end_effector_wrench6":
                raise ValueError("role_zero_preserving_isotropic normalization requires end_effector_wrench6")
        if self.future_force_target_mode is not None and self.future_force_target_mode not in FUTURE_FORCE_TARGET_MODES:
            raise ValueError(f"future_force_target_mode must be one of {FUTURE_FORCE_TARGET_MODES!r}")
        if self.force_deadband_thresholds is not None:
            values = self.force_deadband_thresholds
            if (not isinstance(values, (tuple, list)) or len(values) != self.force_dim
                    or any(isinstance(v, bool) or not isinstance(v, Real)
                           or not math.isfinite(v) or v < 0 for v in values)):
                raise ValueError(f"force_deadband_thresholds requires {self.force_dim} finite nonnegative per-axis values")
            object.__setattr__(self, "force_deadband_thresholds", tuple(float(v) for v in values))
        if self.uses_wrench_sensor:
            if self.wrench_component_units is None or tuple(self.wrench_component_units) != WRENCH_UNITS[:self.force_dim]:
                raise ValueError("wrench_component_units must explicitly confirm selected SI units in fixed axis order")
            if not isinstance(self.wrench_frame, str) or not self.wrench_frame.strip():
                raise ValueError("wrench_frame must explicitly identify the measurement frame")
            if (self.force_std_floor is None or len(self.force_std_floor) != self.force_dim
                    or any(isinstance(v, bool) or not math.isfinite(v) or v <= 0 for v in self.force_std_floor)):
                raise ValueError(f"force_std_floor requires {self.force_dim} finite positive per-axis values")
        elif any(v is not None for v in (self.wrench_component_units, self.wrench_frame, self.force_std_floor)):
            raise ValueError("wrench-only configuration on a legacy force representation")
        if self.timestamp_key != "log_ns":
            raise ValueError("real-robot sampling requires log_ns availability; header clocks need an explicit synchronized availability mapping")
        if self.action_grid_phase_mode not in {"first_action", "circular_mean_initial_window"}:
            raise ValueError("unsupported action grid phase mode")
        if not math.isfinite(self.action_grid_phase_window_s) or self.action_grid_phase_window_s <= 0:
            raise ValueError("action grid phase window must be finite and positive")
        for name in ("action_rate_hz", "torque_rate_hz"):
            if type(getattr(self, name)) is not int:
                raise ValueError(f"{name} must be an integer to preserve nanosecond arithmetic")
        if self.action_rate_hz != 100 or self.torque_rate_hz != 300:
            raise ValueError("this version requires 100 Hz actions and 300 Hz torque slots")
        if tuple(self.joint_names) != tuple(f"Joint{i}_R" for i in range(1, 8)):
            raise ValueError("joint_names must retain Joint1_R through Joint7_R order")
        if (not 1 <= len(self.camera_names) <= 2
                or any(not isinstance(name, str) or not name.strip() or "/" in name
                       for name in self.camera_names)
                or len(set(self.camera_names)) != len(self.camera_names)):
            raise ValueError("one or two distinct nonempty camera names are required")
        for name in ("image_height", "image_width", "max_samples_per_interval"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.max_samples_per_interval < self.samples_per_action:
            raise ValueError("sample capacity must include all three future torque slots")
        for name in ("history_interval_ms", "history_max_samples_per_interval",
                     "future_force_interval_ms", "future_force_max_samples_per_interval"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value <= 0):
                raise ValueError(f"{name} must be a positive integer or None")
        if self.history_sample_capacity < math.ceil(self.history_period_ns * self.torque_rate_hz / 1e9):
            raise ValueError("history sample capacity must cover the nominal samples per interval")
        if self.future_force_period_ns % self.action_period_ns:
            raise ValueError("future force intervals must span whole action periods")
        if self.future_force_period_ns * self.torque_rate_hz % 1_000_000_000:
            raise ValueError("future force intervals require integer nominal sample counts")
        if self.future_force_sample_capacity < self.samples_per_future_force_interval:
            raise ValueError("future force capacity must cover the nominal interval")
        for name in ("history_duration_s", "state_max_age_ms", "camera_max_age_ms",
                     "action_match_tolerance_ms", "torque_match_tolerance_ms"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not math.isclose(self.history_duration_s * self.action_rate_hz,
                            round(self.history_duration_s * self.action_rate_hz), abs_tol=1e-8):
            raise ValueError("history duration must contain a whole number of action intervals")
        history_count = self.history_duration_s * 1e9 / self.history_period_ns
        if self.history_intervals < 1 or not math.isclose(history_count, self.history_intervals, abs_tol=1e-8):
            raise ValueError("history duration must contain a whole number of history intervals")
        if self.action_match_tolerance_ms * 1e6 > self.action_period_ns / 2:
            raise ValueError("action tolerance must not exceed half an action period")
        if self.torque_match_tolerance_ms * 1e6 > 1e9 / self.torque_rate_hz / 2:
            raise ValueError("torque tolerance must not exceed half a torque period")

    @property
    def force_dim(self):
        return {"flange_force3": 3, "joint_torque7": 7, "end_effector_wrench6": 6,
                "end_effector_force3": 3}[self.force_representation]

    @property
    def uses_wrench_sensor(self):
        return self.force_representation in {"end_effector_wrench6", "end_effector_force3"}

    @property
    def raw_schema_version(self):
        return WRENCH_SCHEMA_VERSION if self.uses_wrench_sensor else RAW_SCHEMA_VERSION

    @property
    def force_timestamp_stream(self):
        return "ft_sensor" if self.uses_wrench_sensor else "disturbance"

    @property
    def action_period_ns(self):
        return 1_000_000_000 // self.action_rate_hz

    @property
    def history_intervals(self):
        return round(self.history_duration_s * 1e9 / self.history_period_ns)

    @property
    def history_period_ns(self):
        return self.action_period_ns if self.history_interval_ms is None else self.history_interval_ms * 1_000_000

    @property
    def history_sample_capacity(self):
        return self.max_samples_per_interval if self.history_max_samples_per_interval is None else self.history_max_samples_per_interval

    @property
    def samples_per_action(self):
        return self.torque_rate_hz // self.action_rate_hz

    @property
    def future_force_period_ns(self):
        return (self.action_period_ns if self.future_force_interval_ms is None
                else self.future_force_interval_ms * 1_000_000)

    @property
    def samples_per_future_force_interval(self):
        return self.future_force_period_ns * self.torque_rate_hz // 1_000_000_000

    @property
    def resolved_future_force_target_mode(self) -> str:
        return self.future_force_target_mode or "endpoint"

    @property
    def future_force_sample_capacity(self):
        return (self.max_samples_per_interval if self.future_force_max_samples_per_interval is None
                else self.future_force_max_samples_per_interval)

    @property
    def state_max_age_ns(self):
        return round(self.state_max_age_ms * 1e6)

    @property
    def camera_max_age_ns(self):
        return round(self.camera_max_age_ms * 1e6)

    def to_dict(self):
        values = asdict(self)
        for name in ("wrench_component_units", "wrench_frame", "force_std_floor",
                     "force_deadband_thresholds", "force_normalization_mode",
                     "future_force_target_mode",
                     "history_interval_ms", "history_max_samples_per_interval",
                     "future_force_interval_ms", "future_force_max_samples_per_interval"):
            if values[name] is None:
                values.pop(name)
        if self.force_representation == "joint_torque7":
            values.pop("force_representation")  # Exact compatibility with existing checkpoints.
        if self.action_grid_phase_mode == "first_action":
            # Preserve the exact serialized v1 config for existing checkpoints.
            values.pop("action_grid_phase_mode")
            values.pop("action_grid_phase_window_s")
        return values

    @classmethod
    def from_dict(cls, values):
        values = dict(values)
        if "action_grid_phase_mode" not in values:
            values["action_grid_phase_mode"] = "first_action"
        for name in ("camera_names", "joint_names", "wrench_component_units", "force_std_floor", "force_deadband_thresholds"):
            if name in values and values[name] is not None:
                values[name] = tuple(values[name])
        return cls(**values)

    def contract_dict(self):
        version = (LEGACY_REAL_ROBOT_SAMPLING_VERSION if self.action_grid_phase_mode == "first_action"
                   else REAL_ROBOT_SAMPLING_VERSION)
        result = {"sampling_version": version,
                "raw_schema_version": RAW_SCHEMA_VERSION,
                "contact_representation": "joint_external_torque",
                "force_source_topic": EXTERNAL_TORQUE_TOPIC,
                "force_source_field": EXTERNAL_TORQUE_FIELD,
                "force_timestamp_stream": "disturbance",
                "gravity_compensation": "unverified", "internal_torque_input": False,
                "qvel_input": False,
                "qpos_unit": "rad", "action_unit": "rad", "torque_unit": "N*m",
                "joint_names": tuple(self.joint_names), "camera_names": tuple(self.camera_names),
                "image_preprocessing": "RGB uint8 / 255; bilinear antialias resize to model dimensions; optional ImageNet normalization from model config",
                "synthetic_terminal_hold": False,
                "input_clock_semantics": "recorder availability proxy; headers are diagnostics only",
                "config": self.to_dict()}
        if self.history_interval_ms is not None or self.history_max_samples_per_interval is not None:
            result.update(sampling_version=INDEPENDENT_HISTORY_SAMPLING_VERSION,
                          history_packing={"duration_s": self.history_duration_s,
                              "interval_ns": self.history_period_ns, "interval_count": self.history_intervals,
                              "sample_capacity": self.history_sample_capacity,
                              "boundary": "(left,right]", "samples": "all_native_available_samples",
                              "overflow": "error_no_truncation"})
        if self.force_representation == "flange_force3":
            from .flange_force import conversion_contract
            result.update(contact_representation="flange_force3", force_unit="N",
                          force_dim=3, force_conversion=conversion_contract(),
                          input_clock_semantics="recorder availability proxy; exact header identity pairs source frames; force available at max(source log times)")
        if self.uses_wrench_sensor:
            result.update(raw_schema_version=WRENCH_SCHEMA_VERSION,
                          contact_representation=self.force_representation, force_dim=self.force_dim,
                          primary_force_dataset="observations/ee_wrench", force_source_topic=WRENCH_TOPIC,
                          force_timestamp_stream="ft_sensor", gravity_compensation="applied_upstream",
                          force_axes=WRENCH_AXES[:self.force_dim], force_component_units=WRENCH_UNITS[:self.force_dim],
                          force_coordinate_frame=self.wrench_frame,
                          force_reference_point="sensor measurement reference; no spatial transform applied",
                          force_units_provenance="explicit training configuration; raw source_native metadata retained",
                          normalization_policy=(
                              "training native samples once; zero-preserving role-isotropic RMS scaling with configured floors; no clipping"
                              if self.force_normalization_mode == "role_zero_preserving_isotropic"
                              else "training native samples once; per-axis z-score with configured floors; no clipping"
                          ),
                          additional_gravity_compensation=False)
            if self.force_normalization_mode is not None:
                result["force_normalization_mode"] = self.force_normalization_mode
            if self.force_normalization_mode == "role_zero_preserving_isotropic":
                result["force_role_scale_groups"] = {
                    "lateral_xy": [0, 1], "axial_z": [2], "moment_xy": [3, 4], "moment_z": [5],
                }
            if self.force_representation == "end_effector_force3":
                result.pop("torque_unit")
                result.update(force_unit="N", source_force_axes=WRENCH_AXES,
                              source_force_component_units=WRENCH_UNITS, force_channel_indices=(0, 1, 2),
                              channel_selection="observations/ee_wrench[:, :3]; before normalization and encoding",
                              moment_input=False, moment_target=False)
        if self.future_force_interval_ms is not None or self.future_force_max_samples_per_interval is not None or self.future_force_target_mode is not None:
            result["future_force_packing"] = {
                "interval_ns": self.future_force_period_ns,
                "sample_capacity": self.future_force_sample_capacity,
                "nominal_samples_per_interval": self.samples_per_future_force_interval,
                "boundary": "(left,right]", "sample_rate_hz": self.torque_rate_hz,
                "packing": "fixed_nominal_slots_with_independent_missing_masks"}
            if self.future_force_target_mode is not None:
                result["future_force_packing"]["target_mode"] = self.future_force_target_mode
                result["future_force_target_mode"] = self.future_force_target_mode
        if self.force_deadband_thresholds is not None:
            result["force_preprocessing"] = {
                "version": "symmetric_physical_deadband_v1",
                "thresholds": self.force_deadband_thresholds,
                "units": (WRENCH_UNITS[:self.force_dim] if self.uses_wrench_sensor
                          else ("N",) * 3 if self.force_representation == "flange_force3"
                          else ("N*m",) * 7),
                "rule": "abs(x_i) <= threshold_i -> 0; otherwise keep x_i",
                "stage": "physical values before float32 packing and normalization",
                "applies_to": ("online_history", "posterior_future_force", "endpoint_target",
                               "interval_target", "training_normalization"),
                "mask_policy": "zero is a valid measurement; masks and timestamps unchanged",
                "prediction_semantics": "deadband-processed physical force; predictions are not hard-thresholded",
            }
        return result
