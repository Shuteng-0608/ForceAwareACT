"""The timing benchmark uses the real aggregator and has no motor transport."""
import json
import time

import numpy as np
import pytest

from force_aware_act.control.contracts import ShadowConfig
from force_aware_act.control.readonly_aggregation import ReadonlyAggregationProcess, quantiles


def test_quantiles_and_empty_input():
    assert quantiles([])=={'count':0}
    assert quantiles(np.array([1.,2.,3.]))['p50']==2.


def test_process_aggregates_available_predictions_without_motor_commands(tmp_path):
    output=tmp_path/'aggregation'
    process=ReadonlyAggregationProcess(ShadowConfig(query_hz=100,action_chunk_len=20),output)
    try:
        now=time.monotonic_ns()
        anchor=process.origin_ns+(now-process.origin_ns)//10_000_000*10_000_000
        process.publish(np.zeros((20,7)).tolist(),query_id=1,anchor_ns=anchor,completed_ns=now)
        # Wait for several diagnostic execution slots; not a throughput assertion.
        time.sleep(.08)
    finally:
        report=process.close()
    assert not report['errors'] and report['received_predictions']==1
    assert report['startup_warmup_messages']==1
    assert process.startup_warmup_ms>=0
    assert report['proposals']>0 and not report['motor_commands_sent']
    assert report['anchor_to_first_use_ms']['count']==1
    rows=[json.loads(line) for line in (output/'execution.jsonl').read_text().splitlines()]
    valid=[r for r in rows if 'proposal' in r]
    assert valid and all(r['tick_ns']>=now for r in valid)
    assert all(not r['motor_commands_sent'] for r in rows)
    with pytest.raises(FileExistsError):ReadonlyAggregationProcess(ShadowConfig(),output)


def test_startup_queue_warmup_is_acknowledged_without_any_action_or_prediction(tmp_path):
    process=ReadonlyAggregationProcess(ShadowConfig(),tmp_path/'startup_only')
    report=process.close()
    assert report['startup_warmup_messages']==1
    assert not report['errors'] and not report['motor_commands_sent']
    assert report['received_predictions']==report['used_predictions']==report['proposals']==0
