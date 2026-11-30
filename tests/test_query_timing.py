"""Rate changes preserve the action clock and causal candidate selection."""
import numpy as np
import pytest

from force_aware_act.control.contracts import ShadowConfig
from force_aware_act.control.execution import TemporalExecutor, ActionUnavailable
from force_aware_act.control.query_timing import QuerySchedule


@pytest.mark.parametrize('hz,period', [(50,20_000_000),(100,10_000_000)])
def test_query_clock_skips_overruns_and_never_repeats(hz, period):
    s=QuerySchedule(123,ShadowConfig(query_hz=hz))
    assert s.begin(124)==123
    with pytest.raises(ValueError):s.begin(125)
    assert s.finish(123+period//2)==123+period
    with pytest.raises(ValueError):s.begin(123+period-1)
    assert s.begin(123+period+1)==123+period
    assert s.finish(123+3*period+1)==123+4*period
    assert s.missed_slots==2
    assert s.begin(123+6*period+1)==123+6*period
    assert s.missed_slots==4


@pytest.mark.parametrize('mode', ['recency','official','newest'])
def test_100hz_predictions_match_same_absolute_target_tick(mode):
    config=ShadowConfig(query_hz=100,action_chunk_len=20,aggregation=mode)
    ex=TemporalExecutor(0,'test',config)
    for j in range(5):
        # All chunks predict the same underlying trajectory despite differing indices.
        actions=np.repeat(np.arange(j,j+20)[:,None],7,axis=1)/1000
        ex.submit(actions,query_id=j,start_ns=j*10_000_000,observed_ns=j*10_000_000,
                  available_ns=j*10_000_000+8_000_000,run_id='test',now_ns=48_000_000)
    row=ex.sample(40_000_000)
    assert row['query_ids']==[0,1,2,3]  # Current query cannot exist before completion.
    assert row['chunk_indices']==[4,3,2,1]
    np.testing.assert_allclose(row['action_rad'],[.004]*7)
    with pytest.raises(ActionUnavailable):ex.sample(250_000_000)


@pytest.mark.parametrize('bad', [True,100.,0,75,200])
def test_only_integer_supported_query_rates(bad):
    with pytest.raises(ValueError):ShadowConfig(query_hz=bad)


def test_100hz_supported_for_act_contact_and_motion_at_model_boundary():
    config=ShadowConfig(query_hz=100)
    config.validate_query_model('act')
    config.validate_query_model('contact')
    config.validate_query_model('motion')
    for kind in ['dual-zero','unknown']:
        with pytest.raises(ValueError,match='only for ACT'):config.validate_query_model(kind)
