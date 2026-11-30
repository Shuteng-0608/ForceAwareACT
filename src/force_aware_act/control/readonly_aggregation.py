"""100 Hz aggregation benchmark. The only output is a journal; no robot API."""
import json
import multiprocessing as mp
from pathlib import Path
import queue
import time
import uuid

import numpy as np

from .contracts import PERIOD_NS, ShadowConfig
from .execution import ActionUnavailable, TemporalExecutor


def quantiles(values):
    return ({'count': len(values), 'p50': float(np.percentile(values, 50)),
             'p99': float(np.percentile(values, 99)), 'max': float(max(values))}
            if len(values) else {'count': 0})


def _worker(config, origin_ns, run_id, inbox, ready, output):
    executor = TemporalExecutor(origin_ns, run_id, ShadowConfig.from_dict(config))
    output = Path(output)
    report = dict(motor_commands_sent=False, aggregation_only=True, errors=[],
                  startup_warmup_messages=0,
                  proposals=0, missing_after_start=0, skipped_ticks=0,
                  new_prediction_ticks=0, repeated_prediction_ticks=0)
    ipc_ms, age_ms, first_use_ms, lateness_ms = [], [], [], []
    received_ids, used_ids = {}, set()
    previous_id = None
    next_tick = origin_ns+((time.monotonic_ns()-origin_ns)//PERIOD_NS+1)*PERIOD_NS
    try:
        output.mkdir(parents=True, exist_ok=False)
        with (output/'execution.jsonl').open('x', buffering=262144) as journal:
            ready.set()
            last_message = time.monotonic_ns()
            while True:
                now = time.monotonic_ns()
                try:
                    message = inbox.get(timeout=max(0., min(.003, (next_tick-now)/1e9)))
                except queue.Empty:
                    message = None
                now = time.monotonic_ns()
                if message is not None:
                    last_message = now
                    if message['kind'] == 'end':
                        break
                    if message['kind'] == 'warmup':
                        # Acknowledged startup traffic primes the parent's lazy
                        # Queue feeder. It contains no actions or model query.
                        report['startup_warmup_messages'] += 1
                        ready.set()
                        continue
                    metadata = message['metadata']
                    executor.submit(message['actions'], **metadata, now_ns=now)
                    received_ids[metadata['query_id']] = metadata
                    ipc_ms.append((now-metadata['available_ns'])/1e6)
                if now >= next_tick:
                    tick = origin_ns+(now-origin_ns)//PERIOD_NS*PERIOD_NS
                    if report['proposals']:
                        report['skipped_ticks'] += (tick-next_tick)//PERIOD_NS
                        lateness_ms.append((now-tick)/1e6)
                    row = dict(tick_ns=tick, evaluated_ns=now, motor_commands_sent=False)
                    try:
                        proposal = executor.sample(tick, now_ns=now)
                        row['proposal'] = proposal
                        newest = proposal['query_ids'][-1]
                        report['new_prediction_ticks' if newest != previous_id else 'repeated_prediction_ticks'] += 1
                        previous_id = newest
                        report['proposals'] += 1
                        age_ms.append(min(proposal['prediction_age_ms']))
                        for query_id in proposal['query_ids']:
                            if query_id not in used_ids:
                                first_use_ms.append((now-received_ids[query_id]['observed_ns'])/1e6)
                                used_ids.add(query_id)
                    except ActionUnavailable as exc:
                        row['unavailable'] = str(exc)
                        if report['proposals']:
                            report['missing_after_start'] += 1
                    journal.write(json.dumps(row)+'\n')
                    next_tick = tick+PERIOD_NS
                if report['proposals'] and now-last_message > 2_000_000_000:
                    raise RuntimeError('prediction producer disappeared')
    except Exception as exc:
        report['errors'].append(type(exc).__name__+': '+str(exc))
    finally:
        report.update(completion_to_receive_ms=quantiles(ipc_ms),
                      newest_prediction_age_ms=quantiles(age_ms),
                      anchor_to_first_use_ms=quantiles(first_use_ms),
                      tick_lateness_ms=quantiles(lateness_ms),
                      received_predictions=len(received_ids), used_predictions=len(used_ids))
        output.mkdir(parents=True, exist_ok=True)
        (output/'report.json').write_text(json.dumps(report, indent=2)+'\n')


class ReadonlyAggregationProcess:
    def __init__(self, config, output):
        self.output = Path(output)
        if self.output.exists():
            raise FileExistsError('use a fresh aggregation output directory')
        self.origin_ns, self.run_id = time.monotonic_ns(), str(uuid.uuid4())
        ctx = mp.get_context('spawn')
        self.inbox, ready = ctx.Queue(maxsize=128), ctx.Event()
        self.process = ctx.Process(target=_worker, args=(config.to_dict(), self.origin_ns,
                                   self.run_id, self.inbox, ready, str(self.output)))
        self.process.start()
        try:
            if not ready.wait(10):
                raise RuntimeError('read-only aggregation failed to initialize')
            ready.clear()
            begin = time.perf_counter()
            self.inbox.put(dict(kind='warmup'), timeout=2)
            if not ready.wait(10):
                raise RuntimeError('read-only aggregation startup IPC warmup failed')
            self.startup_warmup_ms = (time.perf_counter()-begin)*1000
        except BaseException:
            self.process.terminate(); self.process.join(5)
            self.inbox.cancel_join_thread(); self.inbox.close()
            raise

    def publish(self, actions, *, query_id, anchor_ns, completed_ns):
        if not self.process.is_alive():
            raise RuntimeError('read-only aggregation process exited')
        self.inbox.put_nowait(dict(kind='prediction', actions=actions,
            metadata=dict(query_id=query_id, start_ns=anchor_ns, observed_ns=anchor_ns,
                          available_ns=completed_ns, run_id=self.run_id)))

    def close(self):
        try:
            if self.process.is_alive():
                self.inbox.put(dict(kind='end'), timeout=2)
                self.process.join(10)
            if self.process.is_alive():
                self.process.terminate(); self.process.join(5)
                raise RuntimeError('read-only aggregation shutdown timed out')
            if self.process.exitcode:
                raise RuntimeError('read-only aggregation child failed')
            return json.loads((self.output/'report.json').read_text())
        finally:
            if self.process.is_alive():
                self.process.terminate(); self.process.join(5)
            self.inbox.cancel_join_thread(); self.inbox.close()
