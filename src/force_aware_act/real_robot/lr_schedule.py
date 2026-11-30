"""One-based optimizer-step warmup/cosine schedule with strict saved identity."""
import math

VERSION = "real_robot_step_warmup_cosine_v1"


def validate_config(config):
    if set(config) - {"hold_until_step"} != {"version", "total_steps", "warmup_steps", "initial_factor", "minimum_factor"}:
        raise ValueError("unexpected learning-rate schedule fields")
    if config["version"] != VERSION:
        raise ValueError("unknown learning-rate schedule version")
    total, warmup = config["total_steps"], config["warmup_steps"]
    if type(total) is not int or type(warmup) is not int or not 2 <= warmup < total:
        raise ValueError("schedule requires 2 <= warmup_steps < total_steps")
    if "hold_until_step" in config and (type(config["hold_until_step"]) is not int or config["hold_until_step"] < total):
        raise ValueError("invalid extension budget")
    for key in ("initial_factor", "minimum_factor"):
        value = config[key]
        if isinstance(value, bool) or not math.isfinite(value) or not 0 < value <= 1:
            raise ValueError("schedule factors must be finite and in (0, 1]")


def factor(config, step):
    validate_config(config)
    if type(step) is not int or not 1 <= step <= config.get("hold_until_step", config["total_steps"]):
        raise ValueError("learning-rate step outside fixed schedule budget")
    warmup = config["warmup_steps"]
    if step == warmup:
        return 1.0
    if step >= config["total_steps"]:
        return config["minimum_factor"]
    if step <= warmup:
        return config["initial_factor"] + (1 - config["initial_factor"]) * (step - 1) / (warmup - 1)
    progress = (step - warmup) / (config["total_steps"] - warmup)
    minimum = config["minimum_factor"]
    return minimum + (1 - minimum) * (1 + math.cos(math.pi * progress)) / 2


def base_rates(settings):
    return {"main": settings["learning_rate"], "backbone": settings["backbone_learning_rate"]}


def apply_schedule(optimizer, config, step, settings):
    multiplier, bases = factor(config, step), base_rates(settings)
    rates = {}
    for group in optimizer.param_groups:
        name = group["name"]
        group["lr"] = bases[name] * multiplier
        rates[name] = group["lr"]
    return rates


def schedule_state(config, step, settings):
    multiplier = factor(config, step)
    return {"version": VERSION, "completed_steps": step, "factor": multiplier,
            "learning_rates": {key: value * multiplier for key, value in base_rates(settings).items()}}


def validate_saved_schedule(payload, expected):
    saved = payload["run_config"].get("learning_rate_schedule")
    if saved != expected:
        raise ValueError("checkpoint learning-rate schedule differs")
    if expected is None:
        if "lr_schedule_state" in payload:
            raise ValueError("checkpoint contains an undeclared learning-rate schedule")
        return
    wanted = schedule_state(expected, payload["global_step"], payload["training_config"])
    if payload.get("lr_schedule_state") != wanted:
        raise ValueError("checkpoint learning-rate schedule state differs from completed step")
    groups = payload["optimizer_state"]["param_groups"]
    if {g.get("name") for g in groups} != set(wanted["learning_rates"]):
        raise ValueError("checkpoint optimizer groups differ from learning-rate schedule")
    for group in groups:
        if not math.isclose(group["lr"], wanted["learning_rates"][group["name"]], rel_tol=1e-12, abs_tol=1e-18):
            raise ValueError("checkpoint optimizer learning rate differs from schedule")
