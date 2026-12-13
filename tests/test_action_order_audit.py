"""Synthetic tests for tuple permutation and independent paired AUC."""
import importlib.util
from pathlib import Path
import numpy as np
import pytest

SOURCE=Path(__file__).resolve().parents[1]/'docs/research/whole_change_2026-12-08/action_order_audit.py'
spec=importlib.util.spec_from_file_location('fixed_order_audit_tests',SOURCE)
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def fixture(count=2):
    n=count*3;widths=np.arange(1,n+1,dtype=float)/10;times=np.r_[0.,np.cumsum(widths[:-1])];end=float(widths.sum())
    E=np.zeros((n,24));E[:count,0]=1;E[count:2*count,1]=1;E[2*count:,0]=1
    P=np.zeros_like(E);P[:,1]=np.array([1.,2.,8.,4.,0.,6.]) if count==2 else [1.,4.,2.]
    runs=[]
    for j,state in enumerate([0,1,0]):
        lo=j*count;hi=(j+1)*count;runs.append(dict(run_index=j,lo=lo,hi=hi,state=state,start=float(times[lo]),end=float(times[hi]) if hi<n else end))
    return times,E,P,runs,[dict(run_index=1,a_state=0,b_state=1)],end


def test_independent_per_run_reversal_preserves_weighted_means_not_endpoints():
    rows,meta=a.independent_record(*fixture());r=rows[0]
    assert r['endpoint_indices']==[1,2,3,4] and r['reversed_endpoint_source_indices']==[0,3,2,5]
    assert r['P_native']['entry']==6 and r['P_native']['exit']==4 and r['P_native']['T']==4
    assert r['P_reversed']['entry']==3 and r['P_reversed']['exit']==2 and r['P_reversed']['T']==2
    np.testing.assert_allclose(r['features_native'],r['features_reversed'],rtol=0,atol=1e-12)
    _,_,P,_,_,_=fixture();w=meta['widths']
    assert np.average(P[:2,1],weights=w[:2])!=np.average(P[:2,1][::-1],weights=w[:2])
    assert meta['permutation'].tolist()==[1,0,3,2,5,4]


def test_whole_triple_reversal_is_uninformative_different_operation():
    _,_,P,_,_,_=fixture();d=P[:,1]-P[:,0]
    native=min(d[2]-d[1],d[3]-d[4]);whole=d[::-1]
    assert min(whole[2]-whole[1],whole[3]-whole[4])==native
    rows,_=a.independent_record(*fixture());assert rows[0]['P_reversed']['T']!=native


def test_single_event_runs_retained_and_structural_tie_check():
    inputs=list(fixture(1));inputs[1][:]=0
    inputs[1][0,0]=1.;inputs[1][0,1]=1. # A wins exact index tie.
    inputs[1][1,1]=1e-14             # B requires strict advantage over A.
    inputs[1][2,0]=1.;inputs[1][2,1]=1.
    rows,_=a.independent_record(*inputs);r=rows[0]
    assert r['all_singleton'] and r['P_T_unchanged'] and r['E_T_unchanged']
    assert r['E_native']['entry']>0 and r['E_native']['both_positive'] is False
    assert r['features_native']==r['features_reversed']


def test_empty_record_has_no_invented_runs():
    rows,meta=a.independent_record([],np.empty((0,24)),np.empty((0,24)),[],[],1.)
    assert rows==[] and len(meta['permutation'])==0


def test_exact_tie_auc_neutral_and_single_class_null():
    assert a.direct_auc([2.,1.,1.,0.,999.],[0,0,1,1,-1])==.875
    assert a.direct_auc([1.,1.],[0,1])==.5
    assert a.direct_auc([1.,2.],[0,-1]) is None
    assert a.direct_auc([],[]) is None


def test_no_reverse_variation_is_zero_difference_not_exclusion():
    rows=a.paired_groups(['klangio:a','klangio:b','klangio:empty'],['klangio:a']*2+['klangio:b'],[0,1,0],[2.,1.,7.],[2.,1.,7.])
    assert rows[0]['native_auc']==1 and rows[0]['paired_difference']==0 and rows[0]['unchanged_T_actions']==2
    assert rows[1]['native_auc'] is None and rows[1]['paired_difference'] is None
    assert rows[2]['actions']==0 and rows[2]['native_auc'] is None
    assert a.paired_decision(rows,'klangio')['supports_order'] is False


def test_better_than_reversal_but_below_chance_does_not_pass():
    rows=[{'group':'klangio:'+g,'native_auc':.45,'paired_difference':.2} for g in ['a','b']]
    decision=a.paired_decision(rows,'klangio')
    assert decision['all_groups']['paired_difference']>0 and not decision['supports_order']


def test_every_group_omission_and_numeric_zero_required():
    rows=[{'group':'idmt:a','native_auc':.8,'paired_difference':.3},
          {'group':'idmt:b','native_auc':.7,'paired_difference':-.1}]
    decision=a.paired_decision(rows,'idmt');assert decision['all_groups']['pass']
    assert not decision['supports_order'] and len(decision['omissions'])==2
    rows[1]['paired_difference']=1e-10
    assert not a.paired_decision(rows,'idmt')['supports_order']


def test_complete_independent_summary_matches_fixed_synthetic_producer():
    source=SOURCE.with_name('action_order.py')
    spec=importlib.util.spec_from_file_location('order_producer_for_fixture_only',source)
    producer=importlib.util.module_from_spec(spec);spec.loader.exec_module(producer)
    testsource=SOURCE.parents[3]/'tests/test_action_order.py'
    spec=importlib.util.spec_from_file_location('order_summary_fixture',testsource)
    fixturemodule=importlib.util.module_from_spec(spec);spec.loader.exec_module(fixturemodule)
    manifest,rows=fixturemodule.summary_fixture()
    for i,row in enumerate(rows):
        if i%3==0:
            row['P_reversed']['T']=row['P_native']['T'];row['P_T_unchanged']=True;row['all_singleton']=True
    independent=a.summary_from_rows(manifest,rows);expected=producer.summaries(manifest,rows)
    a.io.compare_subset(expected,independent,'All independent midrank-AUC/omissions/sign/subtype summaries')
    assert len(independent['groups'])==8
    assert len(independent['descriptive'])==(2+8)*3*2*2
    expected['primary'][0]['single_group_omissions'][0]['passes']=not expected['primary'][0]['single_group_omissions'][0]['passes']
    with pytest.raises(ValueError):a.io.compare_subset(expected,independent,'Exact omission criterion')
