"""R67 v1. Test newly underwater turnover mass versus time spent at a price."""
import r57_rolling as base
from r57_rolling import DATES, HERE, SILVER, np, pd, duckdb
from r58_timing import B, phases, predict
from r60_anchor import WORK as PREVIOUS

WORK = HERE.parent/"scratch/r67"


def inventory(gross, turnover):
    # 63 sessions in each row. Work backwards from the T-3 close.
    u = turnover[:,:60]/100
    price = np.ones_like(u)
    price[:, :-1] = 1/np.cumprod(gross[:,59:0:-1],axis=1)[:,::-1]
    final = np.prod(gross[:,60:],axis=1)
    band = (price>final[:,None]) & (price<=1)
    after = np.zeros_like(u)
    after[:,:-1] = np.cumsum(u[:,:0:-1],axis=1)[:,::-1]
    weights = -np.expm1(-u)*np.exp(-after)
    avg = u.mean(axis=1,keepdims=True)
    fixed = -np.expm1(-avg)*np.exp(-avg*np.arange(59,-1,-1))
    def mass(w):
        total = w.sum(axis=1)
        return np.divide((band*w).sum(axis=1),total,out=np.full(len(total),np.nan),where=total!=0)
    g0 = band.mean(axis=1)
    return np.column_stack([100*avg[:,0],g0,mass(fixed),mass(weights)-g0])


def extend(cal):
    WORK.mkdir(exist_ok=True,parents=True)
    db = duckdb.connect(config={"threads":10,"memory_limit":"18GB"})
    sessions = pd.DataFrame(dict(n=np.arange(len(DATES)),trade_date=DATES))
    db.register("sessions",sessions)
    db.execute(f"""
        create temp table p as
        select n,ts_code,stock_daily.close::double/nullif(pre_close,0) gross,
               turnover_rate::double tr
        from '{SILVER}/stock_daily.parquet' join sessions using(trade_date)
        left join '{SILVER}/stock_daily_basic.parquet' using(trade_date,ts_code)
        where trade_date between '20140101' and '20231231'
    """)
    for year in range(2014,2024):
        first,last = sessions.loc[sessions.trade_date.str.startswith(str(year)),"n"].agg(["min","max"])
        frame = db.sql(f"""
            select h.n,h.ts_code,h.gross,h.tr,c.bucket is not null and h.ready as candidate
            from (
              select *, lag(n,62) over a=n-62 and count(gross) over whole=63 and
                   count(tr) over hist=60 as ready
              from p where n between {first-62} and {last}
              window a as (partition by ts_code order by n),
                whole as (partition by ts_code order by n rows between 62 preceding and current row),
                hist as (partition by ts_code order by n rows between 62 preceding and 3 preceding)
            ) h left join '{PREVIOUS.as_posix()}/{year}.parquet' c using(n,ts_code)
            where h.n between {first-62} and {last}
            order by h.ts_code,h.n
        """).df()
        idx = frame.index[frame.candidate & frame.n.map(cal.r60).gt(-.1)].to_numpy()
        factors = np.empty((len(idx),4))
        for start in range(0,len(idx),20000):
            take = idx[start:start+20000,None]+np.arange(-62,1)
            factors[start:start+20000] = inventory(frame.gross.to_numpy()[take],frame.tr.to_numpy()[take])
        values = frame.loc[idx,["n","ts_code"]].copy()
        cols = ["turn60","g0","g2","k"]
        values[cols] = factors
        db.register("calculated",values)
        db.execute(f"""
            copy (
              select z.*,turn60,g0,g2,k from '{PREVIOUS.as_posix()}/{year}.parquet' z
              join calculated using(n,ts_code) where k is not null and g2 is not null order by n,ts_code
            ) to '{WORK.as_posix()}/{year}.parquet' (format parquet)
        """)
        db.unregister("calculated")
        print(year,flush=True)
    db.close()


def run(cal):
    z,opp = base.read_panel(cal,WORK)
    b = [k for k in B if k not in ["e","r"]]+["amp","s","e","r","margin","turn60"]
    m = b+["g0","g2"]
    z,folds = predict(z,cal,dict(B=b,M=m,C=m+["k"]),{"C":{"k":1}})
    s,d = base.summarize(z,cal,folds,opp,run="r67",work=WORK,extra=["xk","xg0","xg2"])
    s["counts"]["nonweak"] = int((d.state!="weak").sum())
    s["phases"] = phases(d)
    (HERE/"r67_results.json").write_text(pd.Series(s).to_json(indent=2,double_precision=12),encoding="utf8")
    print(s["counts"],s["intervals"],s["full"]["days"])
    print({key:s["full"][key]["y3"] for key in [*base.MODELS,"in","out"]})


if __name__=="__main__":
    import sys
    cal = base.calendar()
    if "--reuse-features" not in sys.argv:
        extend(cal)
    run(cal)

