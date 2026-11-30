"""One shared robot configuration, with explicit independent model selection."""
import argparse
import json
import sys
from datetime import datetime
import math
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo

from force_aware_act.control.deployment_config import DEFAULT_REGISTRY, load_deployment_config



def record_manual_result(output):
    """Ask for the task label only after the SDK owner confirmed its stop."""
    report_path = output / 'report.json'
    if not sys.stdin.isatty() or not report_path.exists():
        return
    report = json.loads(report_path.read_text())
    controller = report.get('controller') or {}
    if controller.get('state') != 'SERVO_OFF_CONFIRMED' or controller.get('outcome') == 'aborted':
        return
    try:
        answer = input('停止和下使能已确认。本轮任务完成了吗？[y=完成 / n=未完成 / 回车=未标记] ').strip().lower()
    except (EOFError, KeyboardInterrupt):
        answer = ''
    status = {'y': 'completed', 'n': 'not_completed'}.get(answer, 'unmarked')
    report['task_result'] = dict(source='operator', status=status,
        recorded_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat())
    report_path.write_text(json.dumps(report, indent=2) + '\n')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--model', required=True, help='name in models/registry.json, e.g. act or contact')
    parser.add_argument('--model-registry', type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument('--checkpoint-selection', choices=('action', 'force', 'moment'),
                        help='registered checkpoint: action/best.pt (default), force/best_force.pt, '
                             'moment/best_moment.pt; loads the whole model, including action weights')
    parser.add_argument('--goal-id', help='explicit override, must exist in this configuration')
    parser.add_argument('--seconds', type=float)
    parser.add_argument('--query-hz', type=int, choices=(50,100),
                        help='explicit 50/100 Hz inference override for ACT/Contact/Motion; execution remains 100 Hz')
    parser.add_argument('--aggregation', choices=('recency','official','newest'),
                        help='override this run: recency favors newer predictions; official uses ranked exponential weights; newest selects one prediction')
    parser.add_argument('--official-decay', type=float,
                        help='finite ranked coefficient, used only by official: positive favors older predictions, zero averages, negative favors newer predictions')
    parser.add_argument('--decay-ms', type=float,
                        help='positive finite time constant in milliseconds, used only by recency; smaller favors newer predictions more strongly')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--record-video', action='store_true', help='save camera RGB MP4s and frame timestamps')
    parser.add_argument('--enable-control', action='store_true')
    parser.add_argument('--operator-confirmed-no-contact', action='store_true')
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args(argv)
    try:
        deployment = load_deployment_config(args.config, args.model,
            registry_path=args.model_registry, goal_id=args.goal_id, query_hz=args.query_hz,
            aggregation=args.aggregation, official_decay=args.official_decay, decay_ms=args.decay_ms,
            checkpoint_selection=args.checkpoint_selection)
        seconds = deployment.seconds if args.seconds is None else args.seconds
        maximum = min(deployment.max_seconds, 3.) if args.prepare_only else deployment.max_seconds
        if not math.isfinite(seconds) or not 0 < seconds <= maximum:
            raise ValueError(f'seconds must be in (0,{maximum:g}] for the selected configuration')
        output = args.output
        if output is None and args.enable_control:
            stamp = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S_%f')
            phase = 'prepare' if args.prepare_only else 'rollout'
            weight_suffix = '' if deployment.checkpoint_selection == 'action' else f'_{deployment.checkpoint_selection}'
            label = (deployment.snapshot()['task_id'] if deployment.selection.config.goal.kind == 'disabled'
                     else deployment.selection.config.goal.goal_id)
            output = deployment.reports_dir / f'{args.model}{weight_suffix}_{label}_{phase}_{seconds:g}s_{stamp}_{uuid4().hex[:6]}'
        command = ['--model-manifest', str(deployment.model_manifest_path),
            '--checkpoint', str(deployment.checkpoint), '--transport', str(deployment.transport),
            '--sdk', str(deployment.sdk), '--robot-ip', deployment.robot_ip,
            '--seconds', str(seconds), '--hud-config', str(deployment.hud_config),
            '--hud-port', str(deployment.hud_port)]
        if deployment.selection.config.goal.kind != 'disabled':
            command += ['--goal-id', deployment.selection.config.goal.goal_id]
        if deployment.hud_enabled:
            command.append('--hud')
        if output is not None:
            command += ['--output', str(output)]
        for flag in ('prepare_only', 'enable_control', 'operator_confirmed_no_contact', 'record_video'):
            if getattr(args, flag):
                command.append('--' + flag.replace('_', '-'))
    except (ValueError, TypeError, KeyError, OSError) as exc:
        parser.error(str(exc))
    from scripts.deployment.run_contact_controller import main as shared_main
    # Existing parser supports ACT and Contact entry names; manifest determines
    # the actual policy kind for all compatible sensor model families.
    result = shared_main(command, policy_kind='act' if deployment.policy_kind == 'act' else 'contact',
                         deployment=deployment)
    if args.enable_control and not args.prepare_only and deployment.selection.config.goal.kind == 'disabled':
        record_manual_result(output)
    return result


if __name__ == '__main__':
    raise SystemExit(main())
