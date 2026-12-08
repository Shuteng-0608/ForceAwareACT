"""One-pass native-stream statistics from explicitly supplied training episodes."""

import numpy as np

from force_aware_act.act_aligned_training.normalization import NormalizationStats, _MomentAccumulator
from .reader import RawEpisode
from .config import RealRobotDataConfig
from .force_preprocessing import apply_force_deadband


def compute_real_robot_normalization_stats(data_root, episodes, config=None, *, minimum_std=1e-2):
    if not np.isfinite(minimum_std) or minimum_std <= 0:
        raise ValueError("minimum_std must be finite and positive")
    config = config or RealRobotDataConfig()
    accumulators = [_MomentAccumulator(7), _MomentAccumulator(7), _MomentAccumulator(config.force_dim)]
    count = 0
    for record in episodes:
        episode = RawEpisode(record.resolve(data_root), config)
        for accumulator, values in zip(accumulators[:2], (episode.qpos, episode.action)):
            accumulator.update(values)
        if config.force_representation == "flange_force3":
            for start in range(0, len(episode.torque), 2048):
                values, valid = episode.force.read(slice(start, start + 2048))
                if valid.any():
                    accumulators[2].update(apply_force_deadband(values[valid], config.force_deadband_thresholds))
        else:
            accumulators[2].update(apply_force_deadband(episode.force, config.force_deadband_thresholds))
        count += 1
    if not count:
        raise ValueError("normalization requires explicit training episodes")
    pairs = [accumulator.finalize(minimum_std) for accumulator in accumulators]
    if config.uses_wrench_sensor:
        floor = np.asarray(config.force_std_floor, dtype=np.float64)
        if config.force_normalization_mode == "role_zero_preserving_isotropic":
            mean_square = accumulators[2].total_square / accumulators[2].count
            lateral_rms = max(float(np.sqrt(0.5 * (mean_square[0] + mean_square[1]))), float(max(floor[0], floor[1])))
            axial_rms = max(float(np.sqrt(mean_square[2])), float(floor[2]))
            moment_xy_rms = max(float(np.sqrt(0.5 * (mean_square[3] + mean_square[4]))), float(max(floor[3], floor[4])))
            moment_z_rms = max(float(np.sqrt(mean_square[5])), float(floor[5]))
            mean = np.zeros(6, dtype=np.float32)
            std = np.array([lateral_rms, lateral_rms, axial_rms, moment_xy_rms, moment_xy_rms, moment_z_rms], dtype=np.float32)
            pairs[2] = mean, std
        else:
            mean, std = accumulators[2].finalize(min(config.force_std_floor))
            pairs[2] = mean, np.maximum(std, np.asarray(config.force_std_floor))
    return NormalizationStats(
        qpos_mean=tuple(pairs[0][0].tolist()), qpos_std=tuple(pairs[0][1].tolist()),
        action_mean=tuple(pairs[1][0].tolist()), action_std=tuple(pairs[1][1].tolist()),
        force_mean=tuple(pairs[2][0].tolist()), force_std=tuple(pairs[2][1].tolist()),
        minimum_std=float(minimum_std))
