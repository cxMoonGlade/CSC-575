"""Exhaustive checks for partition derivatives and independent soft targets."""
import importlib.util
import itertools
from pathlib import Path
import numpy as np
import pytest
from scipy.special import logsumexp

PATH=Path(__file__).resolve().parents[1]/'docs/research/whole_change_2026-12-08/structured_sequence_kernel.py'
spec=importlib.util.spec_from_file_location('structured_sequence_kernel_test',PATH)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

def features(E,x,path):
    changes=np.array([a!=b for a,b in zip(path[:-1],path[1:])],float)
    return np.array([sum(E[i,c] for i,c in enumerate(path)),changes.sum(),x@changes])

def brute(E,x,theta):
    values=np.array([features(E,x,path) for path in itertools.product(range(E.shape[1]),repeat=len(E))])
    energy=values@theta;z=logsumexp(energy)
    return z,np.exp(energy-z)@values

@pytest.mark.parametrize('n,K,theta',[(1,2,[1.,-5.,.3]),(3,2,[.7,-2.,.4]),(4,3,[1.5,.8,-.3]),(3,4,[0.,0.,0.]),(4,2,[.2,-1000.,.9]),(3,3,[2.,1000.,.4])])
def test_partition_and_gradient_match_full_enumeration(n,K,theta):
    rng=np.random.default_rng(20261208+n+K);E=rng.normal(size=(n,K));x=rng.uniform(-1,1,size=n-1);theta=np.asarray(theta)
    z,g=m.partition(E,x,theta);expected_z,expected_g=brute(E,x,theta)
    assert z==pytest.approx(expected_z,abs=2e-11,rel=0)
    assert np.allclose(g,expected_g,atol=3e-10,rtol=0)

def test_finite_difference_gradient_and_convex_directional_curvature():
    E=np.array([[1.,0.,-.2],[.1,1.1,.4],[.9,-.5,.6]]);x=np.array([-.7,.3]);theta=np.array([.8,-.2,.5]);z,g=m.partition(E,x,theta)
    h=1e-5
    for j in range(3):
        step=np.eye(3)[j]*h;plus=m.partition(E,x,theta+step)[0];minus=m.partition(E,x,theta-step)[0]
        assert (plus-minus)/(2*h)==pytest.approx(g[j],abs=2e-9)
    d=np.array([.2,-.7,.4]);plus=m.partition(E,x,theta+h*d)[1];minus=m.partition(E,x,theta-h*d)[1]
    assert d@((plus-minus)/(2*h))>=-1e-10

def test_product_q_expectation_by_enumeration_and_input_immutability():
    E=np.array([[.1,.8],[.9,.3],[.5,-.2]]);x=np.array([-.4,.7]);q=np.array([[.25,.75],[1.,0.],[.4,.6]])
    copies=[a.copy() for a in (E,x,q)]
    expected=sum(np.prod([q[i,c] for i,c in enumerate(path)])*features(E,x,path) for path in itertools.product(range(2),repeat=3))
    assert np.allclose(m.expected_features(E,x,q),expected,atol=1e-15,rtol=0)
    m.partition(E,x,[.7,-.8,.2])
    assert all(np.array_equal(a,b) for a,b in zip((E,x,q),copies))

def test_zero_centered_feature_base_and_joint_identical():
    E=np.array([[1.,0.],[0.,1.],[.5,.5]]);x=np.zeros(2)
    a=m.partition(E,x,[.8,-.2,0.]);b=m.partition(E,x,[.8,-.2,1000.])
    assert a[0]==b[0] and np.array_equal(a[1],b[1]) and a[1][2]==0

def test_large_common_energy_offsets_preserve_gradient():
    E=np.array([[1.,0.],[.1,.9],[.8,.2]]);x=np.array([.3,-.2]);theta=np.array([1.,-1000.,.5]);z,g=m.partition(E,x,theta)
    shifted,shifted_g=m.partition(E+1e5,x,theta)
    assert shifted==pytest.approx(z+3e5,abs=1e-9)
    assert np.allclose(shifted_g,g+np.array([3e5,0.,0.]),atol=1e-9,rtol=0)

def test_empty_chain_and_singleton_have_no_transition_features():
    z,g=m.partition(np.empty((0,2)),np.empty(0),[1.,2.,3.]);assert z==0 and np.array_equal(g,[0.,0.,0.])
    assert np.array_equal(m.expected_features(np.empty((0,2)),np.empty(0),np.empty((0,2))),[0.,0.,0.])
    _,g=m.partition([[0.,0.]],[],[2.,3.,4.]);assert np.array_equal(g,[0.,0.,0.])

@pytest.mark.parametrize('q',[[[0.,0.]],[[.2,.2]],[[1.1,-.1]],[[np.nan,0.]],[[1.,0.,0.]]])
def test_invalid_q_rejected_without_repair(q):
    with pytest.raises(ValueError):m.expected_features([[0.,1.]],[],q)

@pytest.mark.parametrize('E,x,theta', [([[0.,np.inf]],[],[1.,0.,0.]),([[0.]],[],[1.,0.,0.]),([[0.,1.]],[],[1.,0.]),([[0.,1.],[1.,0.]],[np.nan],[1.,0.,0.]),([[0.,1.]],[],[1.,np.nan,0.])])
def test_invalid_partition_inputs_rejected(E,x,theta):
    with pytest.raises(ValueError):m.partition(E,x,theta)
