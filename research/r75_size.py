"""R75 v2. Rolling size-spread shocks and same-date, long-only opportunity cost."""
from r57_rolling import HERE,SILVER,DATES,BOARD_MACRO,calendar,duckdb,np,pd
from r73_transfer import windows

WORK = HERE.parent/"scratch/r75"
ARMS = "MSL"
LABEL = ["gap","y1","sale","y3","y5"]


def build():
    db = duckdb.connect(config={"threads":8,"memory_limit":"18GB"})
    db.execute(BOARD_MACRO)
    sessions = pd.DataFrame(dict(n=np.arange(len(DATES)),trade_date=DATES))
    db.register("sessions",sessions)
    db.execute(f"""
      create temp table scale as
      with ranked as (
        select n+3 as n, ts_code, row_number() over(partition by n order by circ_mv,ts_code)
                /count(*) over(partition by n) frac
        from '{SILVER}/stock_daily_basic.parquet' join sessions using(trade_date)
        where trade_date between '20140101' and '20231231' and code_board(ts_code) is not null
          and circ_mv is not null
      )
      select n, ts_code, case when frac<=.10 then 'M' when frac<=.2 then 'S' else 'L' end tier
      from ranked where frac<=.5
    """)
    db.execute(f"""
      create temp table p as
        select n,ts_code,close/nullif(pre_close,0) g,open/nullif(pre_close,0) jump,
          close/nullif(open,0) intraday
        from '{SILVER}/stock_daily.parquet' join sessions using(trade_date)
        where trade_date between '20140101' and '20231231' and code_board(ts_code) is not null
    """)
    t = db.sql("""
      with path as (
        select n,ts_code,
          case when count(g) over shock=3 then product(g) over shock-1 end loss_window,
          case when lead(n) over a=n+1 then lead(jump) over a-1 end gap,
          case when lead(n) over a=n+1 then lead(intraday) over a end v,
          case when lead(n,2) over a=n+2 then lead(jump,2) over a end open2,
          case when lead(n,3) over a=n+3 then lead(g,2) over a*lead(g,3) over a end g23,
          case when lead(n,5) over a=n+5 then lead(g,4) over a*lead(g,5) over a end g45
        from p window a as (partition by ts_code order by n),
          shock as (partition by ts_code order by n range between 2 preceding and current row)
      )
      select n,tier,count(*) members,avg(loss_window) shock,avg(gap) gap,avg(v)-1 y1,
        avg(v*open2)-1 sale,avg(v*g23)-1 y3,avg(v*g23*g45)-1 y5,count(v*g23) quoted
      from path join scale using(n,ts_code) where loss_window is not null group by n,tier order by n
    """).df()
    db.close()
    t.to_parquet(WORK/"tiers.parquet")


def matrix(x):
    return np.column_stack([np.ones(len(x)),np.maximum(x,0),np.minimum(x,0)])


def estimate(t,key):
    a = t[[k+"_"+key for k in ARMS]].dropna()
    x = a["L_"+key].to_numpy()
    y = (a["M_"+key]-a["S_"+key]).to_numpy()
    design = matrix(x)
    if len(x)<240 or min((x>0).sum(),(x<0).sum())<60 or np.linalg.matrix_rank(design)<3:
        return None
    coef = np.linalg.lstsq(design,y,rcond=None)[0]
    return coef,np.std(y-design@coef,ddof=1),len(x)


def score(t,cal):
    all_days,folds = [],[]
    for start,lo,_,at,end in windows(cal):
        train = t[(t.index>=lo)&(t.index+3<at)]
        f,g = estimate(train,"shock"),estimate(train,"y3")
        row = dict(start=start,signed=False)
        folds.append(row)
        if f is None or g is None or f[1]<=0:
            continue
        b,sd,n = f
        c,_,n3 = g
        d = t[(t.index>=at)&(t.index+3<end)&(t.M_shock<0)&(t.S_shock<0)].copy()
        d["diff"] = d.M_shock-d.S_shock
        d["u"] = d["diff"]-matrix(d.L_shock)@b
        d["direction"] = np.select([d.u<=-sd,d.u>=sd],[1,-1],default=0)
        d = d.loc[d.direction.ne(0)&d[["M_y3","S_y3","L_y3"]].notna().all(axis=1)].copy()
        d.loc[d.index+5>=end,[k+"_y5" for k in ARMS]] = np.nan
        d["start"] = start
        for key in LABEL:
            d["D_"+key] = d["M_"+key]-d["S_"+key]
        d["J"] = d.D_y3-matrix(d.L_y3)[:,1:]@c[1:]
        d["U"] = d.J-c[0]
        d["gain"] = d.direction*d.D_y3/2
        for k in ARMS:
            d[k+"_tail"] = d[k+"_y3"].le(-.05)
        row.update(signed=True,b=b.tolist(),c=c.tolist(),sd=sd,n=n,n3=n3,
                   A=(d.direction==1).sum(),B=(d.direction==-1).sum())
        all_days.append(d)
    return pd.concat(all_days).join(cal[["date","month","year","state"]]),folds


def spread(t,key):
    return (t.loc[t.direction==1,key].mean()-t.loc[t.direction==-1,key].mean())/2


def interval(d,num):
    rng = np.random.default_rng(7501)
    starts = rng.integers(0,num,size=(4999,(num+19)//20))
    idx = ((starts[:,:,None]+np.arange(20))%num).reshape(4999,-1)[:,:num]
    means = []
    for arm in [1,-1]:
        a = d.loc[d.direction==arm,"J"].reindex(range(num)).to_numpy()
        means.append(np.nanmean(a[idx],axis=1))
    return np.nanquantile((means[0]-means[1])/2,[.025,.975]).tolist()


def profile(t):
    out = dict(days=len(t),W=spread(t,"J"),G=spread(t,"D_y3")/2,
               adjusted=spread(t,"J")/2,W_U=spread(t,"U"),frequency=t.gain.mean())
    for side,key in [(1,"A"),(-1,"B")]:
        a = t[t.direction==side]
        values = a.drop(columns=["year","direction"]).mean(numeric_only=True).to_dict()
        out[key] = dict(days=len(a),months=a.month.nunique(),same_sign=(a["diff"]*side<0).sum(),
                        y5_days=a.D_y5.count(), **values)
    return out


def run():
    cal = calendar()
    a = pd.read_parquet(WORK/"tiers.parquet").pivot(index="n",columns="tier")
    a.columns = [k+"_"+v for v,k in a.columns]
    d,folds = score(a,cal)
    d.to_csv(WORK/"events.csv")
    start = cal.date.searchsorted(pd.Timestamp("2016-01-01"))
    out = dict(full=profile(d),late=profile(d[d.year>=2022]),folds=folds,
               both=sum(r["signed"] and r["A"]>0 and r["B"]>0 for r in folds),
               leave={str(y):spread(d[d.year!=y],"J") for y in range(2016,2024)},
               ci=interval(d.rename(index=lambda i:i-start),len(DATES)-start))
    for key in ["year","state"]:
        out[key] = {str(k):profile(g) for k,g in d.groupby(key)}
    (HERE/"r75_results.json").write_text(pd.Series(out).to_json(indent=2,double_precision=12)+"\n",
                                         encoding="utf8",newline="\n")
    print(out["full"],out["ci"],out["leave"])


if __name__=="__main__":
    import sys
    WORK.mkdir(parents=True,exist_ok=True)
    if "--built" not in sys.argv:
        build()
    run()
