from fractions import Fraction
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pytest

HERE=Path(__file__).resolve().parents[1]/'docs/research/whole_change_2026-12-08'
sys.path.insert(0,str(HERE))
import sequence_resolution_certificate as c


def energy(path,E,theta,rank,mu):
    alpha,beta,gamma=map(Fraction.from_float,theta)
    result=sum(alpha*Fraction.from_float(float(E[i,j])) for i,j in enumerate(path))
    return result+sum(beta+gamma*(Fraction.from_float(float(rank[i]))-Fraction.from_float(mu))
                      for i in range(len(path)-1) if path[i]!=path[i+1])


def test_exact_slack_and_equality_do_not_use_a_float_tolerance():
    exact=c.coefficients([1.,-1.,0.],.5)
    assert exact['slacks']['singleton_with_neighbor']['sign']==0
    assert not exact['exclusions']['singleton_with_neighbor']
    below=np.nextafter(-1.,-np.inf)
    strict=c.coefficients([1.,below,0.],.5)
    assert strict['slacks']['singleton_with_neighbor']['sign']==1
    assert strict['exclusions']['singleton_with_neighbor']
    assert Fraction(int(strict['M']['numerator']),int(strict['M']['denominator']))==Fraction.from_float(below)


@pytest.mark.parametrize('n,k',[(2,2),(4,3),(5,3)])
def test_every_exact_maximizer_obeys_strict_exclusions(n,k):
    rng=np.random.default_rng(8+n)
    E=rng.integers(0,5,(n,k))/4
    rank=rng.integers(0,5,n-1)/4
    theta=[1.,-1.5,.5];mu=.5
    certificate=c.coefficients(theta,mu)
    candidates=list(product(range(k),repeat=n))
    values=[energy(p,E,theta,rank,mu) for p in candidates]
    for path,value in zip(candidates,values):
        if value==max(values):c.verify_shapes(certificate,c.run_shapes(np.array(path)))


def test_return_and_nonreturn_two_cell_runs_are_distinct():
    certificate=c.coefficients([1.,-1.25,0.],.5)
    assert certificate['exclusions']['two_cell_return']
    assert not certificate['exclusions']['two_cell_nonreturn_or_endpoint']
    with pytest.raises(ValueError,match='exclusion'):
        c.verify_shapes(certificate,c.run_shapes(np.array([0,0,1,1,0,0])))
    path=np.array([0,0,1,1,2,2])
    c.verify_shapes(certificate,c.run_shapes(path))
    E=np.eye(3)[path];rank=np.zeros(5);theta=[1.,-1.25,0.]
    best=max(energy(p,E,theta,rank,.5) for p in product(range(3),repeat=6))
    assert energy(path,E,theta,rank,.5)==best


def test_first_and_last_singletons_are_not_protected_by_n_prefix():
    certificate=c.coefficients([1.,-1.5,0.],.5)
    for path in ([0,1,1],[0,0,1]):
        shape=c.run_shapes(np.array(path))
        assert shape['singleton_with_neighbor']==1
        with pytest.raises(ValueError,match='singleton'):
            c.verify_shapes(certificate,shape)


@pytest.mark.parametrize('path',[[],[0],[1,1]])
def test_whole_file_constant_or_empty_has_no_neighbor(path):
    certificate=c.coefficients([1.,-1.5,0.],.5)
    shape=c.run_shapes(np.array(path,dtype=int))
    assert shape['singleton_with_neighbor']==0
    c.verify_shapes(certificate,shape)


def test_actual_closed_score_range_and_rank_are_verified():
    result=c.ranges(np.array([[0.,1.],[.5,.25]]),np.array([.9]))
    assert result['E_min']==0 and result['E_max']==1
    for E in (np.array([[0.,1.01]]),np.array([[-.01,1.]]),np.array([[np.nan,1.]])):
        with pytest.raises(ValueError):c.ranges(E,np.empty(0))
    with pytest.raises(ValueError):c.ranges(np.ones((2,2)),np.array([np.nan]))
    with pytest.raises(ValueError):c.ranges(np.ones((2,2)),np.array([1.01]))


def test_actual_transition_operation_checked_against_exact_upper_bound():
    certificate=c.coefficients([1.,-1.5,.5],.5)
    bound=c.actual_transition_bound(certificate,np.array([0.,.5,1.]))
    assert Fraction(int(bound['numerator']),int(bound['denominator']))==Fraction(-5,4)
    assert c.actual_transition_bound(certificate,np.array([])) is None


@pytest.mark.parametrize('theta,mu',[([-1.,0.,1.],.5),([1.,0.,-1.],.5),([1.,np.nan,0.],.5),([1.,0.,1.],1.1)])
def test_invalid_assumptions_cannot_receive_a_certificate(theta,mu):
    with pytest.raises(ValueError):c.coefficients(theta,mu)
