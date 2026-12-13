"""Combinatorial compatibility, including unconstrained nodes and conflicting targets."""
import importlib.util
from pathlib import Path
import pytest
P=Path(__file__).resolve().parents[1]/'docs/research/whole_change_2026-12-08/reference_path_feasibility.py'
spec=importlib.util.spec_from_file_location('reference_path_feasibility_test',P)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

def edge(i,pair,category=None):
    return dict(edge_index=i,time=float(i+1),target_pair=pair,reference_category=category or ('matched_reference_change' if pair is not None else 'unmatched_nonstable'),reference_id=None)

def test_consistent_chain_including_stable_targets():
    r=m.inspect_chain(4,[edge(0,[0,1]),edge(1,[1,1],'stable_interior'),edge(2,[1,2])])
    assert r['feasible'] and r['constrained_nodes']==4 and r['known_edges']==3 and not r['conflicts']

def test_unknown_gap_does_not_require_same_states():
    r=m.inspect_chain(4,[edge(0,[0,1]),edge(1,None),edge(2,[2,3])])
    assert r['feasible'] and r['constrained_nodes']==4 and r['unknown_edges']==1

def test_conflict_lists_both_adjacent_targets_and_shared_node():
    r=m.inspect_chain(3,[edge(0,[0,1]),edge(1,[2,2],'stable_interior')])
    assert not r['feasible'] and r['conflicting_nodes']==1 and r['consistent_constrained_nodes']==2
    c=r['conflicts'][0];assert c['event_index']==1 and c['incoming']['prescribed_shared_node_label']==1 and c['outgoing']['prescribed_shared_node_label']==2

@pytest.mark.parametrize('nodes',[0,1,5])
def test_no_known_targets_preserve_every_unconstrained_node(nodes):
    r=m.inspect_chain(nodes,[edge(i,None,'outside_reference') for i in range(max(0,nodes-1))])
    assert r['feasible'] and r['constrained_nodes']==0 and r['unconstrained_nodes']==nodes

def test_free_endpoints_and_aggregation_keep_null_groups():
    a=m.inspect_chain(4,[edge(0,None),edge(1,[1,2]),edge(2,None)])
    a['zero_reference_support']=False
    b=m.inspect_chain(1,[]);b['zero_reference_support']=True
    r=m.aggregate([a,b]);assert r['nodes']==5 and r['constrained_nodes']==2 and r['unconstrained_nodes']==3 and r['zero_reference_records']==1
    assert m.aggregate([])['records']==0

def test_missing_edge_or_unknown_label_is_rejected():
    with pytest.raises(ValueError):m.inspect_chain(3,[edge(0,[0,1])])
    with pytest.raises(ValueError):m.inspect_chain(2,[edge(0,[0,24])])
    with pytest.raises(ValueError):m.inspect_chain(2,[edge(0,None,'stable_interior')])
