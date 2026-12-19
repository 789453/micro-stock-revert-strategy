"""R59 v1. Match at the close, with replacement, before using labels."""
import r57_rolling as base
from r53_volume_reversal import BLOCKS
from r57_rolling import DATES, HERE, SILVER, np, pd, duckdb
from scipy.spatial.distance import cdist

WORK = HERE.parent / "scratch/r59"
CALIPERS = {"h":.01,"r2":.015,"r1":.015,"j":.015,"past":.10,"sigma":.01}
RANKS = ["price","mv","liq","turn","e","r","v","w","s"]


def panel():
    db = duckdb.connect(config={"threads":10,"memory_limit":"18GB"})
    sessions = pd.DataFrame(dict(n=np.arange(len(DATES)),trade_date=DATES))
    db.register("sessions",sessions)
    db.execute(f"""
        create temp table p as
        select n,ts_code, stock_daily.close/nullif(pre_close,0)-1 ret, amount,
               turnover_rate tr,sell_sm_amount-buy_sm_amount net,sell_sm_amount+buy_sm_amount tot
        from '{SILVER}/stock_daily.parquet' join sessions using(trade_date)
        join '{SILVER}/stock_daily_basic.parquet' using(trade_date,ts_code)
        join '{SILVER}/stock_moneyflow.parquet' using(trade_date,ts_code)
        where trade_date between '20140101' and '20231231'
    """)
    return db.sql(f"""
        with extended as (
          select z.*,b.ret r1,c.ret r2,(a.tr+b.tr+c.tr)/(3*nullif(z.turn,0)) v,
             (a.net+b.net+c.net)/nullif(a.tot+b.tot+c.tot,0) i,
             (a.tot+b.tot+c.tot)/nullif(a.amount+b.amount+c.amount,0) s
          from '{base.WORK.as_posix()}/20??.parquet' z
          join p a on z.n=a.n and z.ts_code=a.ts_code
          join p b on z.n=b.n+1 and z.ts_code=b.ts_code
          join p c on z.n=c.n+2 and z.ts_code=c.ts_code
          where z.bucket<=20
        ) select *, i-f w from extended
        where i<>0 and v is not null and s is not null
        order by n,ts_code
    """).df()


def matched(z):
    a = z[list(CALIPERS)].astype(float)/pd.Series(CALIPERS)
    b = base.ranks(z,RANKS)/2+.5
    x = pd.concat([a,b],axis=1)
    v = x.to_numpy()
    scaled = v/np.sqrt([6]*12+[3]*3)
    side = z.i.to_numpy()
    hits = []
    for idx in z.groupby(["n","board","bucket"],sort=False).indices.values():
        left,right = idx[side[idx]>0],idx[side[idx]<0]
        if not len(left) or not len(right):
            continue
        cost = cdist(scaled[left],scaled[right],"sqeuclidean")
        cost[cdist(v[left,:6],v[right,:6],"chebyshev")>1] = np.inf
        best = cost.argmin(axis=1)
        valid = np.isfinite(cost[np.arange(len(left)),best])
        hits.append(np.column_stack([left[valid],right[best[valid]]]))
    p,q = np.vstack(hits).T
    y = z.loc[p,["n","bucket","ts_code"]].reset_index(drop=True)
    y["other"] = z.ts_code.to_numpy()[q]
    for k in base.OUTCOMES+["i"]:
        y["sell_"+k] = z[k].to_numpy()[p]
        y["buy_"+k] = z[k].to_numpy()[q]
        y["diff_"+k] = y["sell_"+k]-y["buy_"+k]
    y[x.columns] = v[p]-v[q]
    return y


def report(pairs,cal,save=False):
    mature = pairs.n+3 < len(cal)
    a = pairs[mature & pairs[["diff_y3","diff_a3","diff_tail"]].notna().all(axis=1)]
    g = a.groupby("n")
    d = g.mean(numeric_only=True).join(cal[["date","year","month","state"]])
    d["pairs"] = g.size()
    d["controls"] = g.other.nunique()
    d["max_weight"] = a.groupby(["n","other"]).size().groupby(level=0).max()/d.pairs
    if save:
        d.to_csv(WORK/"daily.csv")
    def stats(b):
        res = dict(days=len(b),pairs=int(b.pairs.sum()),mean_controls=b.controls.mean(),
                   mean_max_weight=b.max_weight.mean(),max_weight=b.max_weight.max())
        for t in ["sell","buy","diff"]:
            res[t] = {k:b[t+"_"+k].mean() for k in ["y3","a3","tail","repair","i"]}
        return res
    ans = dict(locked=len(pairs),locked_days=pairs.n.nunique(),immature=int((~mature).sum()),
               missing=int(mature.sum()-len(a)),full=stats(d),
               balance=d[[*CALIPERS,*RANKS]].mean().to_dict(),
               intervals=base.interval(d.diff_y3,d.month),
               min_leave_year=min(d.loc[d.year!=y,"diff_y3"].mean() for y in d.year.unique()),
               by_year={str(k):stats(g) for k,g in d.groupby("year")},
               by_period={str(y):stats(d[d.year.between(y,end)]) for y,end in BLOCKS},
               by_state={str(k):stats(g) for k,g in d.groupby("state")},aux={})
    for k in ["gap","y1","y5"]:
        y = pairs[pairs["diff_"+k].notna()]
        ans["aux"][k] = dict(days=y.n.nunique(),pairs=len(y),
                             **y.groupby("n")[[t+"_"+k for t in ["sell","buy","diff"]]].mean().mean().to_dict())
    return ans


if __name__=="__main__":
    WORK.mkdir(exist_ok=True,parents=True)
    cal = base.calendar()
    cal.loc[cal.index<59,"state"] = "unformed"
    z = panel()
    pairs = matched(z)
    s = report(pairs,cal,True)
    s["by_size"] = {str(bucket):report(pairs[pairs.bucket==bucket],cal) for bucket in [5,10,20]}
    s["by_size"]["bottom10"] = report(pairs[pairs.bucket<=10],cal)
    (HERE/"r59_results.json").write_text(pd.Series(s).to_json(indent=2,double_precision=12),encoding="utf8")
    print(s["full"],s["intervals"],s["balance"])


