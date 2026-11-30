"""Freeze the best weights available at each prespecified decision."""
import json
import os


def record_decisions(directory, step, action_stalled, model, current, best, controller):
    labels = []
    if step in (20000, 50000, 100000):
        labels.append((f"budget_{step}", "fixed_updates"))
    if action_stalled or step == 150000:
        labels.append(("sufficient", "action_patience" if action_stalled else "extension_cap"))
    for label, reason in labels:
        target = directory / "decisions" / label
        marker = target / "selection.json"
        if marker.is_file():
            continue
        target.mkdir(exist_ok=True, parents=True)
        names = ["best.pt"]
        if model == "contact":
            names.extend(["best_force.pt", "best_moment.pt"])
        for name in names:
            source = directory / name
            temporary = target / (name + ".writing")
            temporary.unlink(missing_ok=True)
            os.link(source, temporary)
            os.replace(temporary, target / name)
        result = dict(decision_step=step, reason=reason, best_action_metric=best,
                      current_action_metric=current, action_controller=controller, checkpoints=names)
        pending = target / "selection.json.writing"
        pending.write_text(json.dumps(result, indent=2, allow_nan=False))
        os.replace(pending, marker)
