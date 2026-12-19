"""R70 v2. Explain a fixed selection, using same-clock pre-shock exposures."""
from itertools import product

from r57_rolling import BOARD_MACRO, DATES, HERE, SILVER, duckdb, np, pd

SCRATCH = HERE.parent / "scratch"
WORK = SCRATCH / "r70"
ARMS = ("M", "F")
METRICS = ["y", "peer", "up", "down", "common_part", "net_beta", "intercept",
           "residual", "a3", "tail", "members", "original"]


def clock():
    day = pd.read_csv(SCRATCH / "r65/daily.csv", index_col="n",
                      usecols=["n", "date", "state", "common"])
    w = day.index[day.state.eq("weak")]
    day["episode"] = pd.Series(w, index=w).diff().gt(20).cumsum()+1
    day["year"] = day.date.str[:4].astype(int)
    return day


def market_quotes():
    """P(s) is leave-one-out. Eligibility at s is needed only for inclusion in P."""
    db = duckdb.connect(config={"threads": 10, "memory_limit": "18GB"})
    db.execute(BOARD_MACRO)
    sessions = pd.DataFrame(dict(n=np.arange(len(DATES)), trade_date=DATES))
    db.register("sessions", sessions)
    db.execute(f"""
        create temp table m as
        select n+1 as n, ts_code, row_number() over(partition by n order by circ_mv,ts_code)
                   /count(*) over(partition by n) <= .2 as small
        from '{SILVER}/stock_daily_basic.parquet' join sessions using(trade_date)
        where trade_date between '20140101' and '20231231'
          and circ_mv is not null and code_board(ts_code) is not null
    """)
    db.execute(f"""
        create temp table p as
        select n, ts_code, close::double/nullif(pre_close,0) as gross,
               close::double/nullif(open,0) as first_day
        from '{SILVER}/stock_daily.parquet' join sessions using(trade_date)
        where trade_date between '20140101' and '20231231' and code_board(ts_code) is not null
    """)
    db.execute("""
        create temp table quotes as
        with price as (
            select n-1 as n,ts_code,
                case when lead(n,2) over a=n+2 then
                     first_day*lead(gross) over a*lead(gross,2) over a-1 end as y
            from p window a as (partition by ts_code order by n)
        )
        select price.*, case when m.small and p.gross is not null then y end as contribution
        from price left join m using(n,ts_code) left join p using(n,ts_code)
        where y is not null and price.n>=0
    """)
    db.execute(f"""
        copy (
          with sums as (
            select n,sum(contribution) as total,count(contribution) as num from quotes group by n
          )
          select n,ts_code,y,case when contribution is not null then
                  (total-contribution)/nullif(num-1,0) else total/nullif(num,0) end as peer
          from quotes join sums using(n) order by ts_code,n
        ) to '{WORK.as_posix()}/clock.parquet' (format parquet)
    """)
    db.close()


def window_bounds(n, t):
    return np.searchsorted(n, (t-245,t-5))


def fit_history(y, p):
    """Prior three-session returns overlap. Coefficients are used only as point estimates."""
    if len(p)<120 or (p>0).sum()<30 or (p<0).sum()<30:
        return None
    x = np.column_stack((np.ones(len(p)), np.maximum(p,0), np.minimum(p,0)))
    coef, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    return coef if rank==3 else None


def exposures(names):
    db = duckdb.connect(config={"threads":6})
    db.register("targets", names[["n","ts_code"]])
    history = db.sql(f"""
        select n,ts_code,y,peer from '{WORK.as_posix()}/clock.parquet'
        where peer is not null and ts_code in (select ts_code from targets)
        order by ts_code,n
    """).df()
    db.close()
    dates = names.groupby("ts_code").n.unique()
    records = []
    for code, q in history.groupby("ts_code",sort=False):
        n, y, p = q.n.to_numpy(),q.y.to_numpy(),q.peer.to_numpy()
        for t in dates.loc[code]:
            lo, hi = window_bounds(n,t)
            co = fit_history(y[lo:hi],p[lo:hi])
            if co is None:
                continue
            pos = np.searchsorted(n,t)
            realized = p[pos] if pos<len(n) and n[pos]==t else np.nan
            records.append((t,code,*co,realized))
    return pd.DataFrame(records,columns=["n","ts_code","intercept","up","down","peer"])


def sign_flip(values):
    x = np.asarray(values,dtype=float)
    if not len(x):
        return np.nan
    return np.mean([np.sum(x*np.asarray(s)) >= np.sum(x) for s in product((-1,1),repeat=len(x))])


def leave_min(x):
    return ((x.sum()-x)/(len(x)-1)).min() if len(x)>1 else np.nan


def summarize(day):
    names = [k+"_"+v for k in ["M","F","diff"] for v in METRICS]
    def stat(a):
        return dict(days=len(a),**a[names].mean().to_dict())
    weak = day[day.state=="weak"]
    groups = weak.groupby("episode")[names].mean()
    rebound = (weak.M_peer+weak.F_peer)>0
    complete = weak[(weak.M_members==10)&(weak.F_members==10)]
    return dict(full=stat(day),weak=stat(weak),nonweak=stat(day[day.state!="weak"]),
                late=stat(day[day.year>=2022]),full_tens=stat(complete),
                up_market=stat(weak[rebound]),flat_or_down=stat(weak[~rebound]),
                episodes=[dict(group=int(i),first=g.date.iloc[0],last=g.date.iloc[-1],**stat(g))
                          for i,g in weak.groupby("episode")],
                equal_groups=groups.mean().to_dict(),min_leave=leave_min(groups.diff_residual),
                one_sided=sign_flip(groups.diff_residual))


def run():
    cal = clock()
    sample = cal[cal.common]
    z = pd.read_parquet(SCRATCH/"r69/locked.parquet",columns=["n","ts_code","arm","y3"])
    z = z[z.n.isin(sample.index)].rename(columns={"y3":"y"})
    x = exposures(z)
    x.to_parquet(WORK/"exposures.parquet",index=False)
    prior = pd.concat([pd.read_parquet(SCRATCH/f"r64/{year}.parquet",
                       columns=["n","ts_code","bucket","a3","tail"]) for year in range(2016,2024)])
    linked = z.merge(x,on=["n","ts_code"]).merge(prior,on=["n","ts_code"])
    linked = linked[linked.peer.notna() & linked.y.notna()].copy()
    linked["common_part"] = linked.up*linked.peer.clip(lower=0)+linked.down*linked.peer.clip(upper=0)
    linked["net_beta"] = linked.y-linked.common_part
    linked["residual"] = linked.net_beta-linked.intercept
    linked.to_parquet(WORK/"attribution.parquet",index=False)
    d = sample.copy()
    for arm in ARMS:
        g = linked[linked.arm==arm].groupby("n")
        part = g[METRICS[:-2]].mean()
        part["members"] = g.size()
        part["original"] = z[z.arm==arm].groupby("n").y.mean()
        d = d.join(part.add_prefix(arm+"_"))
    d = d[(d.M_members>=8)&(d.F_members>=8)].copy()
    for col in METRICS:
        d["diff_"+col] = d["M_"+col]-d["F_"+col]
    d.to_csv(WORK/"daily.csv")
    s = summarize(d)
    s["original_days"] = len(sample)
    s["original_weak"] = int(sample.state.eq("weak").sum())
    (HERE/"r70_results.json").write_text(pd.Series(s).to_json(indent=2,double_precision=12),encoding="utf8")
    print(s["weak"]["days"],s["full_tens"]["days"],s["one_sided"],s["min_leave"])
    print(s["equal_groups"])


if __name__=="__main__":
    WORK.mkdir(exist_ok=True,parents=True)
    market_quotes()
    run()
