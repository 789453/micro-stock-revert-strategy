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
