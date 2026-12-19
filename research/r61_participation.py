"""R61 v1. Isolated microcap retraining and ex-post linear decomposition."""
import r57_rolling as base
from r57_rolling import DATES, HERE, SILVER, np, pd, duckdb
from r58_timing import B, phases, predict
from r60_anchor import WORK as PREVIOUS

WORK = HERE.parent / "scratch/r61"


def extend():
    WORK.mkdir(exist_ok=True, parents=True)
    db = duckdb.connect(config={"threads":10,"memory_limit":"18GB"})
    sessions = pd.DataFrame(dict(n=np.arange(len(DATES)),trade_date=DATES))
    db.register("sessions",sessions)
    db.execute(f"""
        create temp table p as
        select n,ts_code,amount,sell_sm_amount+buy_sm_amount tot
        from '{SILVER}/stock_daily.parquet' join sessions using(trade_date)
        join '{SILVER}/stock_moneyflow.parquet' using(trade_date,ts_code)
        where trade_date between '20140101' and '20231231'
    """)
    for year in range(2014,2024):
        first,last = sessions.loc[sessions.trade_date.str.startswith(str(year)),"n"].agg(["min","max"])
        db.execute(f"""
          copy (
            with before_shock as (
              select n,ts_code,case when count(tot) over hist=20 and count(amount) over hist=20
                then sum(tot) over hist/nullif(sum(amount) over hist,0) end s0
              from p where n between {first-22} and {last}
              window hist as (partition by ts_code order by n range between 22 preceding and 3 preceding)
            )
            select z.*,s0,1-z.s/s0 k
            from '{PREVIOUS.as_posix()}/{year}.parquet' z join before_shock using(ts_code,n)
            where s0<>0 order by n,ts_code
          ) to '{WORK.as_posix()}/{year}.parquet' (format parquet)
        """)
    db.close()


def project(z, d):
    cols = ["mv","price","liq","turn","sigma","past","e","r","margin","h","j","v","s0"]
    x = base.ranks(z,cols).to_numpy()
    x = np.column_stack([np.ones(len(x)),x])
    y = z.a3.to_numpy()
    residuals = np.full(len(z),np.nan)
    for n,idx in z.groupby("n").indices.items():
        if not d.at[n,"common"]:
            continue
        valid = idx[~np.isnan(y[idx])]
        if len(valid)<40:
            continue
        coef,_,rank,_ = np.linalg.lstsq(x[valid],y[valid],rcond=None)
        if rank==x.shape[1]:
            residuals[valid] = y[valid]-x[valid]@coef
    z["residual"] = residuals
    for k in base.MODELS:
        chosen = z.groupby("n")[k].rank(method="first",ascending=False)<=10
        d[k+"_resid"] = z[chosen].groupby("n").residual.mean()
    p = d[d.C_resid.notna()]
    out = dict(days=len(p), by_year=p.groupby("year").size().to_dict())
    for k in base.MODELS:
        out[k] = dict(relative=p[k+"_a3"].mean(),resid=p[k+"_resid"].mean())
    out["delta"] = base.interval(p.C_resid-p.M_resid,p.month)
    return out


def run():
    cal = base.calendar()
    z,opp = base.read_panel(cal, WORK, cap=10)
    b = [k for k in B if k not in ["e","r"]]+["amp"]
    m = b+["s0"]
    z,folds = predict(z,cal,dict(B=b,M=m,C=m+["k"]),{"C":{"k":1}})
    s,d = base.summarize(z,cal,folds,opp,run="r61",work=WORK,extra=["xk","xs0","xv"])
    s["by_size"].pop("10to20")
    s["by_size"].pop("bottom20")
    s["phases"] = phases(d)
    s["projection"] = project(z,d)
    d.to_csv(WORK/"daily.csv")
    (HERE/"r61_results.json").write_text(pd.Series(s).to_json(indent=2,double_precision=12),encoding="utf8")
    print(s["counts"],s["intervals"],s["full"]["days"],s["projection"])
    print({key:s["full"][key]["y3"] for key in [*base.MODELS,"in","out"]})


if __name__=="__main__":
    import sys
    if "--reuse-features" not in sys.argv:
        extend()
    run()

