"""R58 v1. Small-order timing at a fixed rolling estimation clock."""
import r57_rolling as base
from r57_rolling import DATES, HERE, SILVER, np, pd, duckdb, ranks
import lightgbm as lgb

WORK = HERE.parent / "scratch/r58"
B = ["h","j","l","g","r2","r1","v","e","r","mv","price","liq","turn","sigma"]


def extend():
    WORK.mkdir(exist_ok=True, parents=True)
    db = duckdb.connect(config={"threads":10,"memory_limit":"18GB"})
    sessions = pd.DataFrame(dict(n=np.arange(len(DATES)), trade_date=DATES))
    db.register("sessions", sessions)
    db.execute(f"""
        create temp table p as
        select n,ts_code, open/nullif(pre_close,0)-1 g,stock_daily.close/nullif(pre_close,0)-1 ret,
        turnover_rate tr,sell_sm_amount-buy_sm_amount net,sell_sm_amount+buy_sm_amount tot
        from '{SILVER}/stock_daily.parquet' join sessions using(trade_date)
        join '{SILVER}/stock_daily_basic.parquet' using(trade_date,ts_code)
        join '{SILVER}/stock_moneyflow.parquet' using(trade_date,ts_code)
        where trade_date between '20140101' and '20231231'
    """)
    for year in range(2014,2024):
        db.execute(f"""
            copy (
              select z.*, a.g,b.ret r1,c.ret r2,
                (a.tr+b.tr+c.tr)/(3*nullif(z.turn,0)) v,
                (a.net+b.net+c.net)/nullif(a.tot+b.tot+c.tot,0) i,
                (b.net+c.net)/nullif(b.tot+c.tot,0)-a.net/nullif(a.tot,0) u
              from '{base.WORK.as_posix()}/{year}.parquet' z
              join p a on z.n=a.n and z.ts_code=a.ts_code
              join p b on z.n=b.n+1 and z.ts_code=b.ts_code
              join p c on z.n=c.n+2 and z.ts_code=c.ts_code
              where i>0 and v is not null and u is not null and a.g is not null
              order by z.n,z.ts_code
            ) to '{WORK.as_posix()}/{year}.parquet' (format parquet)
        """)
    db.close()


def predict(z, cal, blocks, monotone=None, *, cashflow_test=False):
    days = z.n.to_numpy()
    labels = z.a3-z.groupby("n").a3.transform("mean")
    x = ranks(z, list(dict.fromkeys([c for c in sum(blocks.values(), []) if c!="qc"] + ["e","r","f"])))
    if cashflow_test:
        # Financial strength is a difference of ranks, not a rank of a difference.
        financial = ranks(z,["cash","debt"])
        z["qc"] = x["qc"] = (financial.cash-financial.debt)/2
        penalized = z.a3-.05*z["tail"]
        centered = penalized-penalized.groupby(z.n).transform("mean")
    z["q"] = (x.e+x.r)/2
    z["xf"] = x.f
    for c in ["i","v","u","x","s","margin","k","s0","g0","g2"]:
        if c in x:
            z["x"+c] = x[c]
    z["H"] = x.h
    folds = []
    for start in pd.date_range("2016-01-01","2023-07-01",freq="6MS"):
        first = cal.date.searchsorted(start)
        match = ((z.date >= start-pd.DateOffset(months=20)).to_numpy()
                 & (days+3<first) & labels.notna().to_numpy())
        test = (days>=first) & (days<cal.date.searchsorted(start+pd.DateOffset(months=6)))
        hist = z.loc[match,"n"]
        weights = 1/hist.groupby(hist).transform("size")
        row = dict(start=str(start.date()), train_days=hist.nunique(),train_slots=int(match.sum()),
                   predicted=int(test.sum()))
        if cashflow_test and hist.nunique()<60:
            row["predicted"] = 0
            folds.append(row)
            continue
        for k, cols in blocks.items():
            params = dict(objective="regression", learning_rate=.05, num_leaves=7,
                          min_data_in_leaf=200,max_bin=31,seed=58,deterministic=True,
                          force_col_wise=True,num_threads=6,verbosity=-1)
            if monotone and k in monotone:
                params["monotone_constraints"] = [monotone[k].get(c,0) for c in cols]
            target = centered if cashflow_test and k in ("M","C") else labels
            data = lgb.Dataset(x.loc[match,cols],target[match],weight=weights/weights.mean())
            model = lgb.train(params,data,num_boost_round=60)
            z.loc[test,k] = model.predict(x.loc[test,cols],num_threads=6)
            row[k] = dict(zip(cols,model.feature_importance("gain").tolist()))
        folds.append(row)
        print(row["start"],flush=True)
    return z.loc[(z.date.dt.year>=2016) & z[next(iter(blocks))].notna()].copy(),folds


def phases(d):
    stats = {}
    for phase in range(3):
        a = d[d.common & ((d.index-d.index[0])%3==phase)]
        block = {"days":len(a)}
        for k in base.MODELS:
            y = a[k+"_y3"]
            block[k] = dict(mean=y.mean(), sd=y.std(), worst=y.min(),
                            gross=np.sqrt(84)*y.mean()/y.std(),
                            after30=np.sqrt(84)*(y.mean()-.003)/y.std(),
                            required3=.003+3*y.std()/np.sqrt(84),
                            required4=.003+4*y.std()/np.sqrt(84))
        stats[str(phase)] = block
    return stats


def run():
    cal = base.calendar()
    z, opp = base.read_panel(cal, WORK)
    m = B+["i","f"]
    z, folds = predict(z,cal,dict(B=B,M=m,C=m+["u"]),{"C":{"u":1}})
    s,d = base.summarize(z,cal,folds,opp,run="r58",work=WORK,extra=["xi","xv","xu"])
    s["phases"] = phases(d)
    (HERE/"r58_results.json").write_text(pd.Series(s).to_json(indent=2,double_precision=12),encoding="utf8")
    print(s["counts"],s["intervals"],s["full"]["days"])
    print({key:s["full"][key]["y3"] for key in [*base.MODELS,"in","out"]})


if __name__=="__main__":
    import sys
    if "--reuse-features" not in sys.argv:
        extend()
    run()
