"""R72 v2. Day-by-day cross sections for the sellability-clock contrast."""
from r57_rolling import HERE, DATES, SILVER, calendar, duckdb, np, pd
from r60_anchor import WORK as PREVIOUS
from r71_margin import circular_ci
from threadpoolctl import threadpool_limits

WORK = HERE.parent/"scratch/r72"
VARS = ["shift_q", "x", "prev_x", "sum_q", "usual_gap", "usual_day",
        "h", "j", "g", "r1", "r2", "l", "amp", "v", "s", "price", "mv",
        "liq", "turn", "sigma", "past", "e", "r", "margin"]
DEP = ["gap", "y1", "sale", "y3", "a3", "tail"]


def build():
    db = duckdb.connect(config={"threads":8, "memory_limit":"18GB"})
    sessions = pd.DataFrame(dict(n=np.arange(len(DATES)), trade_date=DATES))
    db.register("sessions",sessions)
    db.execute(f"""
      create temp table p as
        select n,ts_code,turnover_rate q, amount/nullif(vol*stock_daily.close,0) z,
               open/nullif(pre_close,0)-1 as gap, stock_daily.close/nullif(open,0)-1 intraday
        from '{SILVER}/stock_daily.parquet' join sessions using(trade_date)
        left join '{SILVER}/stock_daily_basic.parquet' using(trade_date,ts_code)
        where trade_date between '20140101' and '20231231'
    """)
    db.execute(f"""
      create temp table factors as
        select n, ts_code, q, lag(q) over a q1,
            case when count(z) over b=20 then lag(z) over a/nullif(avg(z) over b,0)-1 end prev_x,
            case when count(gap) over b=20 then avg(gap) over b end usual_gap,
            case when count(intraday) over b=20 then avg(intraday) over b end usual_day,
            case when lead(n,2) over a=n+2 then lead(gap,2) over a end gap2
        from p window a as (partition by ts_code order by n),
          b as (partition by ts_code order by n range between 22 preceding and 3 preceding)
        qualify lag(n) over a=n-1
    """)
    db.execute(f"""
      copy (
        select z.*, (q-q1)/nullif(q+q1,0) shift_q, (q+q1)/nullif(turn,0) sum_q,
             prev_x, usual_gap, usual_day, (1+z.y1)*(1+gap2)-1 sale
        from '{PREVIOUS.as_posix()}/20??.parquet' z join factors using(n,ts_code)
        where z.n between 0 and {len(DATES)-1}
          and {' and '.join(k+' is not null' for k in VARS)}
        order by n,ts_code
      ) to '{WORK.as_posix()}/signals.parquet' (format parquet)
    """)
    db.close()


def regress(x, y, groups):
    # Remove group intercepts by mean subtraction in each date.
    base = np.column_stack((x, x*x, x[:, 0]*x[:,1], x[:,0]*x[:,2], y))
    nby = np.bincount(groups)
    sums = np.zeros((len(nby), base.shape[1]))
    np.add.at(sums,groups,base)
    base -= (sums/nby[:,None])[groups]
    j = x.shape[1]*2
    control, terms, target = base[:,:j], base[:,j:j+2], base[:,j+2:]
    resid = terms-control@np.linalg.lstsq(control,terms,rcond=1e-10)[0]
    if np.linalg.svd(resid,compute_uv=False)[-1]<=1e-8:
        return None
    beta = np.linalg.lstsq(base[:,:j+2],target,rcond=1e-10)[0]
    k0, k1 = beta[-2]*.25, -beta[-1]*.25
    return np.r_[k0,k1,k0-k1]


def summarize(day):
    return dict(days=len(day), slots=day.slots.sum(), **day.drop(columns="slots").mean().to_dict())


def run():
    cal = calendar()
    a = pd.read_parquet(WORK/"signals.parquet")
    a["year"] = a.n.map(cal.year)
    opp = a.groupby(["year","bucket"]).agg(slots=("n","size"), days=("n","nunique"),
                                             names=("ts_code","nunique")).reset_index()
    z = a[a.bucket<=20].reset_index(drop=True)
    del a
    rank = (z.groupby("n")[VARS].rank()-.5).div(z.groupby("n").n.transform("size"),axis=0)-.5
    ok = z[DEP].notna().all(axis=1)
    xx, yy = rank.to_numpy(dtype=float), z[DEP].to_numpy(dtype=float)
    seg = z.board.astype(str)+"_"+z.bucket.astype(str)
    group = pd.factorize(seg)[0]
    records = []
    with threadpool_limits(limits=1):
        for n, loc in z[ok].groupby("n").groups.items():
            if len(loc)<100:
                continue
            ids = loc.to_numpy()
            b = regress(xx[ids], yy[ids], np.unique(group[ids],return_inverse=True)[1])
            if b is not None:
                records.append([n,len(ids),*b])
    cols = [k+"_"+j for k in ["K0","K1","diff"] for j in DEP]
    day = pd.DataFrame(records,columns=["n","slots",*cols]).set_index("n")
    day.to_csv(WORK/"daily.csv")
    p = z.loc[ok & z.n.isin(day.index)].copy()
    p["cell"] = np.where(p.shift_q>0, "later", "earlier")
    p["cell"] += np.where(p.x>0, "_low_close", "_high_close")
    out = dict(opportunities=opp.to_dict("records"),full=summarize(day),cells={},
               late=summarize(day[day.index.map(cal.year)>=2022]),
               leave={str(y):day.loc[day.index.map(cal.year)!=y,"K0_a3"].mean() for y in range(2014,2024)},
               ci={k:circular_ci(day[k],len(DATES),7201) for k in ["K0_gap","K0_a3","diff_a3"]})
    for k, g in p.groupby("cell"):
        dd = g.groupby("n")[[*DEP,"y5"]].mean()
        out["cells"][k] = dict(days=len(dd),slots=len(g),names=g.ts_code.nunique(),
                               y5_slots=g.y5.count(),y5_days=dd.y5.count(),**dd.mean().to_dict())
    for key in ["year","state"]:
        out[key] = {str(k):summarize(t) for k,t in day.groupby(day.index.map(cal[key]))}
    (HERE/"r72_results.json").write_text(pd.Series(out).to_json(indent=2,double_precision=12)+"\n",
                                        encoding="utf8",newline="\n")
    print(out["full"],out["ci"],out["cells"]["later_low_close"],flush=True)


if __name__=="__main__":
    import sys
    WORK.mkdir(exist_ok=True,parents=True)
    if "--built" not in sys.argv:
        build()
    run()
