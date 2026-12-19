"""Synthetic examples only. No market input or research output is inspected."""
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import r71_margin as margin


def test_margin_counterfactual():
    # Two equal shocks, equal net paydown and opposite gross activity.
    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder)
        dates = pd.bdate_range("2015-01-05", periods=29).strftime("%Y%m%d").tolist()
        prices, scale, loans = [], [], []
        for j in range(60):
            ticker = f"6000{j:02d}.SH"
            for k, dt in enumerate(dates):
                px = 96 if j<2 and k==22 else 100
                prices.append([dt, ticker, 100, px, 100, 50])
                scale.append([dt, ticker, 1+(j>=2), 2])
                repay, buy = (14,10) if j==0 else (10,6)
                if k not in (20,21,22):
                    repay, buy = 10, 10
                loans.append([dt, ticker, 100, repay/3, buy/3])
        for src, fields, rows in [
            ("daily", "open close pre_close amount", prices),
            ("daily_basic", "circ_mv turnover_rate", scale),
            ("margin_detail", "rzye rzche rzmre", loans)
        ]:
            pd.DataFrame(rows, columns=("trade_date ts_code "+fields).split()).to_parquet(out/f"stock_{src}.parquet")
        with patch.multiple(margin, WORK=out, DATES=dates, SILVER=out):
            margin.build()
        trial = pd.read_parquet(out/"signal.parquet").rename(columns={"net":"N", "withdrawal":"D"})
        day = trial.loc[trial.n==23]
        assert len(day)==2
        np.testing.assert_allclose(day[["N", "L", "G"]], [[.04,.04,.20]]*2)
        assert margin.pairs(day).tolist()==[[0,1]]
        np.testing.assert_allclose(day[["y1","y3","y5","gap"]], 0)

def test_new_and_old_turnover_clock():
    from r72_inventory import regress
    from itertools import product
    x = np.array(list(product([-.25, .25], repeat=3)))
    # A fixed board effect and the sign reversal of the older trading clock.
    y = 2+0.004*x[:,0]*x[:,1]-0.004*x[:,0]*x[:,2]
    np.testing.assert_allclose(regress(x, y[:,None], np.zeros(len(x),int)),
                               [.001,.001,0.], atol=1e-14)
    x[:,2] = x[:,1]
    assert regress(x, y[:,None], np.zeros(len(x),int)) is None


def test_blocks_keep_the_event_denominator():
    values = pd.Series([.0004]*25, index=np.arange(0,100,4))
    np.testing.assert_allclose(margin.circular_ci(values,100,7101,times=50), [.0004,.0004])
    assert np.isnan(margin.circular_ci(pd.Series(dtype=float),100,7101)).all()

def test_transfer_partial_slope():
    from r73_transfer import transfer, within
    x = np.tile(np.linspace(-.4,.4,20),40)
    names = np.repeat(np.arange(40),20)
    stocks = pd.Series(np.linspace(-.03,.03,40))
    u = .8 + names*.04 + .12*x + stocks[names].to_numpy()*x*.35
    t = pd.DataFrame(dict(ts_code=names,month=np.tile(np.arange(5),160),p=x,u=u))
    stats,rows = within(t)
    val = transfer(stocks,rows,stats.index)
    np.testing.assert_allclose(val["coef"],.35)
    assert np.isnan(transfer(stocks*0+.1,rows,stats.index)["coef"])


def test_absorption_against_explicit_weighted_dummies():
    from r74_flexibility import absorb
    rng = np.random.default_rng(81514)
    ids = [rng.integers(0,n,120) for n in (10,12,7,4)]
    w = rng.uniform(.1,1.,120)
    dummy = np.column_stack([np.eye(g.max()+1)[g] for g in ids])
    x = rng.normal(size=(120,5))
    sw = np.sqrt(w[:,None])
    expected = x-dummy@np.linalg.lstsq(sw*dummy,sw*x,rcond=None)[0]
    actual,_ = absorb(x.copy(),ids,w)
    np.testing.assert_allclose(actual,expected,atol=1e-8)

def test_rank_halves_and_fixed_quota():
    from r76_rank import position, spearman
    from r77_quota import lock
    r = np.arange(50)
    z = pd.DataFrame(dict(n=1, B=50-r, a3=50-r, ts_code=r,board=r%2,bucket=5))
    assert position(r,np.full(50,50)).tolist()==["H"]*10+["H2"]*10+["M"]*10+["L2"]*10+["L"]*10
    ic = spearman(z).iloc[0]
    np.testing.assert_allclose(ic[["front","back","IC"]],[.5,.5,1])
    z.loc[10:19,"board"] = 1
    p = lock(z)
    assert not set(p["J"].ts_code).intersection(p["H"].ts_code)
    assert p["J"].shared.sum()==5
    assert p["H"].board.value_counts().to_dict()==p["J"].board.value_counts().to_dict()


def test_ceiling_examples():
    from r78_bound import ceiling, conditional
    lo = np.array([-.02,.02,.04])
    hi = np.array([-.02,.08,.12])
    # With a compulsory loss, a high outlier need not be taken at its full value.
    assert ceiling(lo,hi)["upper"]>=conditional(hi)-1e-12
    assert ceiling(np.array([1.,2.]),np.array([4.,3.]))["status"]=="common_positive"
    assert ceiling(-hi-1,-hi)["status"]=="no_positive_mean"
    fixed = np.array([-.01,.03,.01,.02])
    np.testing.assert_allclose(ceiling(fixed,fixed)["upper"],conditional(fixed))

def test_certificate_eliminates_an_extreme_winner():
    from fractions import Fraction
    from r78_certificate import witness
    from r78_bound import ceiling
    # The unconstrained high endpoint 1000 is clipped in the optimum.
    hi = np.array([-2.,4.,1000.])
    low = np.array([-4.,-1.,-2.])
    proof = witness([-2,4,1000])
    assert proof["k"]==1 and proof["A"]=="2" and proof["B"]=="20"
    assert Fraction(proof["square"])==Fraction(112,3)
    np.testing.assert_allclose(ceiling(low,hi)["upper"],proof["upper"])
    assert witness([0,2,3])["k"]==1  # 2 is exactly on the plane and stays active.
    assert Fraction(witness([0,2,3])["square"])==112
    assert witness([0,-2,1])["upper"]==0
    assert witness([1,2,3])["upper"] is None


def test_fixed_phase_spread():
    from r75_size import spread
    q = pd.DataFrame(dict(direction=[1,1,-1],D=[.0002,.0002,-.0002],J=[.004,.004,-.004]))
    np.testing.assert_allclose(spread(q,"D")/2,.0001)
    np.testing.assert_allclose(spread(q,"J"),.004)
