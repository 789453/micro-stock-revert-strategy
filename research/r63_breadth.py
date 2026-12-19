"""R63. Date-level predictions of bottom-decile common repair."""
from r57_rolling import DATES, HERE, SILVER, np, pd, duckdb, BOARD_MACRO, interval

WORK = HERE.parent / "scratch/r63"


def panel():
    db = duckdb.connect(config={"threads":10,"memory_limit":"20GB"})
    db.execute(BOARD_MACRO)
    sessions = pd.DataFrame(dict(n=np.arange(len(DATES)),trade_date=DATES))
    db.register("sessions",sessions)
    db.execute(f"""
        create temp table basic as select n,ts_code,turnover_rate,circ_mv,
          row_number() over(partition by n order by circ_mv nulls last,ts_code)
          /nullif(count(circ_mv) over(partition by n),0) frac
        from '{SILVER}/stock_daily_basic.parquet' join sessions using(trade_date)
        where trade_date between '20140101' and '20231231' and code_board(ts_code) is not null
    """)
    db.execute(f"""
        create temp table p as
        select n,ts_code, close/nullif(pre_close,0)-1 ret, open/nullif(pre_close,0)-1 gap,
               close/nullif(open,0) intraday,turnover_rate tr
        from '{SILVER}/stock_daily.parquet' join sessions using(trade_date)
        left join basic using(ts_code,n)
        where trade_date between '20140101' and '20231231' and code_board(ts_code) is not null
    """)
    rows = []
    for year in range(2014,2024):
        first,last = sessions.loc[sessions.trade_date.str.startswith(str(year)),"n"].agg(["min","max"])
        rows.append(db.sql(f"""
          with features as (
            select n,ts_code,ret,tr,
              case when count(ret) over hist=20 then stddev_samp(ret) over hist end sigma,
              case when count(tr) over hist=20 then avg(tr) over hist end q,
              case when lead(n) over a=n+1 then lead(gap) over a end overnight,
              case when lead(n) over a=n+1 then lead(intraday) over a end p1,
              case when lead(n,2) over a=n+2 then 1+lead(ret,2) over a end g2,
              case when lead(n,3) over a=n+3 then 1+lead(ret,3) over a end g3,
              case when lead(n,5) over a=n+5 then
                       (1+lead(ret,4) over a)*(1+lead(ret,5) over a) end g45
            from p where n between {first-20} and {last+5}
            window a as (partition by ts_code order by n),
            hist as (partition by ts_code order by n range between 20 preceding and 1 preceding)
          ), formed as (
            select f.*,b.frac<=.10 micro, p1*g2*g3-1 y3,
              (b.frac<=.10 and q<>0 and sigma is not null and tr is not null) ready
            from features f join basic b on f.ts_code=b.ts_code and f.n=b.n+1
            where f.n between {first} and {last} and f.ret is not null and b.circ_mv is not null
          )
          select n,avg(ret) b,avg(ret) filter(micro) m,
              median(tr/nullif(q,0)) filter(ready) v,
              avg((ret<=-sigma and tr>=q)::int) filter(ready) pressure,
              avg(overnight) filter(micro) gap,avg(p1-1) filter(micro) y1,
              avg(y3) filter(micro) y,avg(y3) w,avg(p1*g2*g3*g45-1) filter(micro) y5,
              avg((least(p1,p1*g2,p1*g2*g3)<=.95)::int) filter(micro and y3 is not null) stock_tail
          from formed group by n order by n""").df())
    d = sessions.set_index("n").join(pd.concat(rows).set_index("n"))
    d["m3"] = (1+d.m).rolling(3).apply(np.prod,raw=True)-1
    d["r60"] = (1+d.b).rolling(60).apply(np.prod,raw=True)-1
    d.to_csv(WORK/"panel.csv")
    return d


def ridge(x,y):
    mu = x.mean()
    scale = x.std()
    z = ((x-mu)/scale).to_numpy()
    slope = np.linalg.solve(z.T@z/len(y)+.1*np.eye(z.shape[1]),z.T@(y-y.mean())/len(y))
    return mu,scale,slope


def predict(d):
    d["date"] = pd.to_datetime(d.trade_date.astype(str))
    d["month"] = d.date.dt.strftime("%Y%m")
    cols = ["m","b","m3","v","pressure"]
    ok = (d.m<0)&(d.m3<0)&d[cols+["r60"]].notna().all(axis=1)
    d["opportunity"] = ok
    d["alert"] = False
    d["B"] = d["C"] = np.nan
    folds = []
    for t in pd.date_range("2016-01-01","2023-07-01",freq="6MS"):
        hist = d[ok & (d.date>=t-pd.DateOffset(months=20)) &
                 (d.index+3<d.date.searchsorted(t)) & d.y.notna()]
        test = ok & (d.date>=t) & (d.date<t+pd.DateOffset(months=6))
        row = dict(start=str(t.date()),train=len(hist),opportunities=int(test.sum()),signed=False)
        folds.append(row)
        if len(hist)<40 or not hist[cols].std().gt(0).all():
            continue
        row["signed"] = True
        for k,features in [("B",cols[:-1]),("C",cols)]:
            mu,sd,slope = ridge(hist[features],hist.y)
            row[k] = dict(zip(features,slope.tolist()))
            d.loc[test,k] = hist.y.mean()+((d.loc[test,features]-mu)/sd).to_numpy()@slope
        row["q75"] = hist.pressure.quantile(.75)
        d.loc[test,"alert"] = (row["C"]["pressure"]>0)&(d.loc[test,"pressure"]>row["q75"])
    return d[d.date.dt.year>=2016].copy(),folds


def report(a):
    mse = {k:((a.y-a[k])**2).mean() for k in ["B","C"]}
    return dict(days=len(a),months=a.month.nunique(),mean=a[["y","w","B","C","stock_tail"]].mean().to_dict(),
                mean_error={k:(a.y-a[k]).mean() for k in ["B","C"]},
                mse=mse, improvement=1-mse["C"]/mse["B"],loss=(a.y<=-.05).mean(),
                interval=interval(a.y-a.B,a.month))


def run(d):
    d,folds = predict(d)
    d.to_csv(WORK/"daily.csv")
    eligible = d[d[["B","C","y","w"]].notna().all(axis=1)]
    a = eligible[eligible.alert]
    s = dict(folds=folds,positive=sum(r["signed"] and r["C"]["pressure"]>0 for r in folds),
             opportunities=int(d.opportunity.sum()),issued=int(d.alert.sum()),
             all=report(eligible),alert=report(a),others=report(eligible[~eligible.alert]),
             weak=report(a[a.r60<=-.10]),late=report(a[a.date.dt.year>=2022]),
             years={str(k):report(g) for k,g in a.groupby(a.date.dt.year)},
             auxiliary={k:dict(days=d.loc[d.alert,k].count(),mean=d.loc[d.alert,k].mean())
                        for k in ["gap","y1","y5"]})
    (HERE/"r63_results.json").write_text(pd.Series(s).to_json(indent=2,double_precision=12),encoding="utf8")
    print(s["positive"],s["all"],s["alert"],s["late"])


if __name__=="__main__":
    WORK.mkdir(exist_ok=True,parents=True)
    run(panel())

