"""ACT horizon variants share robot settings and preserve the 100 Hz time axis."""
import json

import numpy as np
import pytest

from force_aware_act.control.contracts import ShadowConfig
from force_aware_act.control.deployment_config import ROOT, load_deployment_config
from force_aware_act.control.deployment_model import validate_action_horizon, resolve_prediction_age_ms
from force_aware_act.control.execution import TemporalExecutor, ActionUnavailable
from scripts.deployment.run_robot import main


CONFIG=ROOT/'configs/deployment/sessions/collection_stiffness.json'


@pytest.mark.parametrize('n,library_id,age', [(10,22,100),(20,1,200),(50,23,500),(100,24,1000),(200,25,2000)])
def test_registered_chunk_preview_loads_matching_horizon_and_common_safety(n,library_id,age,capsys):
    model=f'act_chunk{n}'
    selected=load_deployment_config(CONFIG,model)
    reference=load_deployment_config(CONFIG,'act')
    assert selected.selection.config.action_chunk_len==n
    assert selected.selection.config.max_prediction_age_ms==age
    expected=reference.selection.config.to_dict()
    expected.update(action_chunk_len=n,max_prediction_age_ms=age)
    assert selected.selection.config.to_dict()==expected
    assert selected.selection.config.limits==reference.selection.config.limits
    assert selected.selection.config.goal==reference.selection.config.goal
    assert selected.selection.controller_baseline_json==reference.selection.controller_baseline_json
    assert selected.options==reference.options
    assert main(['--config',str(CONFIG),'--model',model])==0
    r=json.loads(capsys.readouterr().out)
    assert not r['hardware_connected'] and not r['commands_sent']
    assert r['model_manifest']['model_library_id']==library_id
    assert r['model_manifest']['action_chunk_len']==n
    assert r['deployment_configuration']['execution']['max_prediction_age_ms']==age
    assert r['goal_selection']['config']['max_prediction_age_ms']==age
    assert f'fresh observations and [{n},7] prediction' in r['sequence']


@pytest.mark.parametrize('n',[10,50,100,200])
def test_long_output_is_not_compressed_or_allowed_past_freshness_limit(n):
    cfg=ShadowConfig(action_chunk_len=n,max_prediction_age_ms=resolve_prediction_age_ms('action_horizon',n))
    executor=TemporalExecutor(0,'chunk-test',cfg)
    actions=np.repeat(np.arange(n)[:,None],7,axis=1)/1000
    executor.submit(actions,query_id=1,start_ns=0,observed_ns=0,available_ns=8_000_000,
                    now_ns=8_000_000,run_id='chunk-test')
    row=executor.sample(90_000_000)
    assert row['chunk_indices']==[9]
    np.testing.assert_allclose(row['action_rad'],[.009]*7)
    if n>20:
        row=executor.sample((n-1)*10_000_000)
        assert row['chunk_indices']==[n-1]
        np.testing.assert_allclose(row['action_rad'],[(n-1)/1000]*7)
    with pytest.raises(ActionUnavailable):executor.sample(n*10_000_000)


def test_act_and_contact_200_boundary_does_not_expand_other_model_horizons():
    assert validate_action_horizon(200,'act')==200
    assert validate_action_horizon(200,'contact')==200
    for kind,n in [('act',201),('contact',201),('motion',200),('dual-zero',200),('act',True),('contact',True)]:
        with pytest.raises(ValueError):validate_action_horizon(n,kind)


@pytest.mark.parametrize('hz', [50,100])
def test_two_second_horizon_retains_all_live_candidates_and_stays_bounded(hz):
    cfg=ShadowConfig(query_hz=hz,action_chunk_len=200,max_prediction_age_ms=2000)
    executor=TemporalExecutor(0,'long-window',cfg)
    for i in range(hz*4):
        anchor=i*cfg.query_period_ns
        executor.submit(np.full((200,7),i/1000),query_id=i,start_ns=anchor,observed_ns=anchor,
                        available_ns=anchor+8_000_000,now_ns=anchor+8_000_000,run_id='long-window')
        row=executor.sample(anchor+10_000_000)
        if i==hz:
            # A prediction older than one second participates in the 2 s aggregate.
            assert row['query_ids'][0]==0 and row['chunk_indices'][0]==101
        assert len(executor.chunks)<=executor.buffer_capacity
    # Exact-expiry samples are excluded; the 100 Hz phase lands on that edge.
    expected_count=hz*2-(hz==100)
    assert len(row['query_ids'])==expected_count
    assert min(row['query_ids'])==hz*4-expected_count


def test_explicit_fixed_cap_remains_available_and_invalid_policies_fail():
    assert resolve_prediction_age_ms(200,200)==200
    assert resolve_prediction_age_ms(2000,10)==100
    for value in ['auto_typo',None,True,0,-1,float('nan'),float('inf')]:
        with pytest.raises(ValueError,match='max_prediction_age_ms'):
            resolve_prediction_age_ms(value,200)
