"""Synthetic formula checks. These tests never load market observations."""
import math
import numpy as np
import pandas as pd
from r57_rolling import interval, ranks, train
from r62_common import weak_groups
from r66_bound import minimum, upper
from r67_inventory import inventory


def test_effect_of_turnover_holding_price_path_fixed():
    gross = np.ones((2,63))
    gross[:,58] = 1.0/1.01
    gross[:,62] = .96
    turnover = np.ones((2,63))
    turnover[0,58] = turnover[1,57] = 15
    values = inventory(gross,turnover)
    assert np.allclose(values[:,1],2/60)
    assert np.allclose(values[0,:3],values[1,:3])
    assert values[0,3] > values[1,3]


def test_equal_hazard_and_constant_price():
    gross = np.ones((1,63))
    gross[:,61] = .98
    values = inventory(gross,np.full_like(gross,2))
    assert np.allclose(values,[[2,1,1,0]])


def test_equal_day_weight_does_not_change_if_one_cross_section_doubles():
    x = np.array([[1.],[-1.],[1.],[-1.]])
    day = np.array([1,1,2,2])
    y = np.array([.01,-.01,.03,-.03])
    idx = [0,1,2,3,2,3]
    np.testing.assert_allclose(train(x,y,day), train(x[idx],y[idx],day[idx]))


def test_average_ranks_and_month_uncertainty():
    frame = pd.DataFrame({"n":[0,0,0,1,1],"value":[0.,1.,1.,10.,20.]})
    np.testing.assert_allclose(ranks(frame,["value"]).value,[-2/3,1/3,1/3,-.5,.5])
    d = pd.Series([-.01,.01,.02,.02])
    avg,lo,hi = interval(d,pd.Series([1,1,2,2]))
    assert np.allclose([avg,lo,hi],[.01,.01-1.96*.01,.01+1.96*.01])


def test_weak_blocks_use_calendar_not_selected_dates():
    frame = pd.DataFrame({"state":["mid"]*42,"date":range(42)})
    frame.loc[[0,20,41],"state"] = "weak"
    quotes = pd.DataFrame(dict(Y=[1.,2.],A=[1.,2.],P=[0.,0.],W=[1.,2.]),index=[0,41])
    assert len(weak_groups(frame,quotes)["groups"])==2
    frame.loc[41,"state"] = "mid"
    frame.loc[40,"state"] = "weak"
    quotes.index = [0,40]
    assert len(weak_groups(frame,quotes)["groups"])==1


def test_support_bound_and_integer_threshold():
    def annualized(a):
        return math.sqrt(84)*np.mean(a)/np.std(a,ddof=1)
    assert math.isclose(annualized([1.,1.,0.,0.]),upper(4,2))
    assert annualized([1.,2.,0.,0.]) < upper(4,2)
    for n in (647,648):
        for target in (3,4):
            k = minimum(n,target)
            assert upper(n,k-1)<target<=upper(n,k)

def test_first_sell_clock_keeps_original_capital_units():
    from r69_clock import components
    overnight, first, end = components(99/96-1,95/99-1,97/96-1)
    assert np.allclose([overnight,first,end],[-4/96,-1/96,2/96])


def test_tied_defensive_ranks_use_code_order():
    from r65_defensive import select
    from r57_rolling import OUTCOMES
    # At the cut-off (11,9) and (10,10) must tie despite division roundoff.
    x = pd.DataFrame({"n":[1]*11,"ts_code":list("ABCDEFGHIJK"),
                      "bucket":[5]*11,"sigma":[11,10,1,2,3,4,5,6,7,8,9],
                      "turn":[9,10,11,1,2,3,4,5,6,7,8],"past":[0]*11,"h":[0]*11})
    for k in OUTCOMES:
        x[k] = [1.,0.]+[0.]*9
    assert np.isclose(select(x).loc[1,"F_y3"],.1)


def test_bootstrap_weights_behave_as_synchronized_months():
    from r68_uncertainty import block_counts
    w = block_counts()
    assert w.shape==(10000,96)
    assert (w.sum(axis=1)==96).all()
