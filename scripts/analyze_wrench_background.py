"""Read native first-window wrench data and propose training-only deadbands."""

import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np


def distribution(values):
    if not len(values):
        return {"count": 0}
    return {"count": len(values), "mean": values.mean(0).tolist(),
            "std": values.std(0).tolist(), "median": np.median(values, 0).tolist(),
            "abs_max": np.abs(values).max(0).tolist(),
            "abs_p95": np.quantile(np.abs(values), .95, axis=0).tolist(),
            "abs_p99": np.quantile(np.abs(values), .99, axis=0).tolist()}


def fit_thresholds(values):
    if not len(values):
        raise ValueError("no training low-speed samples; cannot propose thresholds")
    increments = np.array([.01, .01, .01, .0005, .0005, .0001])
    return np.round(np.ceil(np.quantile(np.abs(values), .99, axis=0) / increments) * increments, 7)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=3.)
    parser.add_argument("--low-speed", type=float, default=.01, help="max absolute joint velocity in rad/s")
    args = parser.parse_args(argv)
    if not (np.isfinite(args.seconds) and args.seconds > 0 and np.isfinite(args.low_speed) and args.low_speed > 0):
        raise ValueError("window and speed must be finite positive")
    if (args.output_dir / "statistics.json").exists():
        raise ValueError("choose a new analysis output directory")
    split = json.loads(args.split.read_text())
    roles = {eid: role for role in ("train", "validation", "test") for eid in split[role + "_episode_ids"]}
    if len(roles) != sum(len(split[r + "_episode_ids"]) for r in ("train", "validation", "test")):
        raise ValueError("split episodes overlap")
    episodes = []
    for path in sorted(args.data_root.glob("*/episode.hdf5")):
        with h5py.File(path, "r") as f:
            start = min(int(f[f"timestamps/{stream}/log_ns"][0]) for stream in f["timestamps"])
            times = f["timestamps/ft_sensor/log_ns"][:].astype(np.int64)
            end = start + round(args.seconds * 1e9)
            if times[-1] < end or np.any(np.diff(times) <= 0):
                raise ValueError(f"{path}: incomplete window or invalid force clocks")
            stop = int(np.searchsorted(times, end, side="left"))
            times = times[:stop]
            values = f["observations/ee_wrench"][:stop]
            if not len(values) or values.shape != (stop, 6) or not np.isfinite(values).all():
                raise ValueError(f"{path}: invalid six-axis samples")
            axes = [x.decode() if isinstance(x, bytes) else str(x) for x in f["metadata/ee_wrench_axes"][:]]
            if axes != ["Fx", "Fy", "Fz", "Tx", "Ty", "Tz"]:
                raise ValueError(f"{path}: unexpected force axis order")
            state_times = f["timestamps/state/log_ns"][:].astype(np.int64)
            indices = np.searchsorted(state_times, times, side="right") - 1
            safe = np.maximum(indices, 0)
            speed = np.abs(f["observations/joint_vel"][:]).max(1)[safe]
            state_valid = (indices >= 0) & (times - state_times[safe] <= 20_000_000)
            low = state_valid & (speed < args.low_speed)
            episodes.append({"id": path.parent.name, "role": roles[path.parent.name],
                "source_sha256": str(f.attrs["source_sha256"]),
                "samples_sha256": hashlib.sha256(times.tobytes() + values.tobytes()).hexdigest(),
                "path": str(path), "source_size": path.stat().st_size, "source_mtime_ns": path.stat().st_mtime_ns,
                "t": (times-start)/1e9, "values": values, "low": low,
                "stats": distribution(values), "low_speed": distribution(values[low]),
                "max_joint_speed_rad_s": float(speed[state_valid].max()),
                "first_force_offset_ms": float((times[0]-start)/1e6)})
    if set(roles) != {e["id"] for e in episodes}:
        raise ValueError("dataset and split episode sets differ")
    if len({e["source_sha256"] for e in episodes}) != len(episodes):
        raise ValueError("duplicate source identities")
    training_low = np.concatenate([e["values"][e["low"]] for e in episodes if e["role"] == "train"])
    thresholds = fit_thresholds(training_low)
    aggregates = {}
    for role in ("all", "train", "validation", "test"):
        selected = [e for e in episodes if role == "all" or e["role"] == role]
        values = np.concatenate([e["values"] for e in selected])
        low = np.concatenate([e["values"][e["low"]] for e in selected])
        aggregates[role] = {"episodes": len(selected), "stats": distribution(values),
            "low_speed": distribution(low), "low_speed_episodes": sum(e["low"].any().item() for e in selected),
            "zero_fraction": (abs(values) <= thresholds).mean(0).tolist(),
            "low_speed_zero_fraction": ((abs(low) <= thresholds).mean(0).tolist() if len(low) else None),
            "positive_zero_count": ((values > 0) & (values <= thresholds)).sum(0).tolist(),
            "negative_zero_count": ((values < 0) & (values >= -thresholds)).sum(0).tolist()}
    report = {"data_root": str(args.data_root.resolve()), "split": str(args.split.resolve()),
        "split_sha256": hashlib.sha256(args.split.read_bytes()).hexdigest(),
        "window": f"[earliest saved log_ns, +{args.seconds}s)", "channels": axes,
        "units": ["N"]*3 + ["N*m"]*3,
        "units_provenance": "User-confirmed units of same FT sensor; no unit conversion",
        "contact_status": "user-suggested noncontact candidate, not certified contact-free",
        "low_speed_condition": f"all abs(qvel)<{args.low_speed}rad/s; causal state age <=20ms",
        "threshold_fit": "training-only low-speed absolute P99, rounded up per axis",
        "force_deadband_thresholds": thresholds.tolist(), "aggregates": aggregates,
        "episodes": [{k:v for k,v in e.items() if k not in ("t","values","low")} for e in episodes]}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir/"statistics.json").write_text(json.dumps(report, indent=2)+"\n")
    (args.output_dir/"candidate.json").write_text(json.dumps({"force_deadband_thresholds": thresholds.tolist()},indent=2)+"\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, plots = plt.subplots(2,3,figsize=(14,7),sharex=True)
    for j, ax in enumerate(plots.flat):
        for e in episodes:
            ax.plot(e["t"], e["values"][:,j], linewidth=.5, alpha=.17, color="#2878ad")
        ax.axhspan(-thresholds[j],thresholds[j],color="green",alpha=.13)
        for sign in (-1,1):
            ax.axhline(sign*thresholds[j],color="green",linestyle="--",linewidth=1)
        ax.set_title(f"{axes[j]} | candidate +/-{thresholds[j]:g}")
        ax.set_ylabel(report["units"][j]); ax.grid(alpha=.2); ax.set_xlim(0,args.seconds)
        if j>=3: ax.set_xlabel("Seconds from earliest saved stream")
    fig.suptitle(f"{len(episodes)} episodes: native first-{args.seconds:g}s wrench (no filtering or demeaning)")
    fig.tight_layout(); fig.savefig(args.output_dir/"first3s.png",dpi=160);plt.close(fig)
    for e in episodes:
        stat = Path(e["path"]).stat()
        if (stat.st_size,stat.st_mtime_ns) != (e["source_size"],e["source_mtime_ns"]):
            raise RuntimeError("dataset changed during read-only analysis")
    print(json.dumps({"thresholds": thresholds.tolist(), "aggregates":aggregates},indent=2))
    return report


if __name__ == "__main__":
    main()
