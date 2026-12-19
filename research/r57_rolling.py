"""R57 v1. Read only the fixed ten-year discovery period. No portfolio simulation."""
from pathlib import Path
import json
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import duckdb
import numpy as np
import pandas as pd
from r53_volume_reversal import BOARD_MACRO, CALENDAR, SILVER

HERE = Path(__file__).resolve().parent
WORK = HERE.parent / "scratch/r57"
DATES = json.loads(CALENDAR.read_text(encoding="utf8"))["sse_notice_dates"]
DATES = [t for t in DATES if "20140101" <= t <= "20231231"]
MODELS = dict(H=1, B=4, M=5, C=6)
FEATURES = ["h", "j", "l", "q", "f", "fq"]
OUTCOMES = ["gap", "y1", "y3", "y5", "a1", "a3", "a5", "tail", "repair"]
RISK = ["price", "mv", "liq", "turn", "sigma", "past"]


def features():
    db = duckdb.connect(config={"threads": 10, "memory_limit": "22GB"})
    db.execute(BOARD_MACRO)
    sessions = pd.DataFrame(dict(n=np.arange(len(DATES)), trade_date=DATES))
    db.register("sessions", sessions)
    # T-1 membership includes stocks without a quote today.
    db.execute(f"""
    create temp table b as
    select s.n, ts_code, circ_mv, turnover_rate, pe_ttm, pb,
           row_number() over(partition by n order by circ_mv nulls last, ts_code)
             / nullif(count(circ_mv) over(partition by n),0) as frac
    from '{SILVER}/stock_daily_basic.parquet' join sessions s using(trade_date)
    where trade_date between '20140101' and '20231231' and code_board(ts_code) is not null
    """)
    db.execute(f"""
    create temp table p as
    select s.n, ts_code, open, high, low, close, pre_close, amount,
           close / nullif(pre_close,0) as gross, turnover_rate, pe_ttm, pb,
           sell_sm_amount-buy_sm_amount as net, sell_sm_amount+buy_sm_amount as total
    from '{SILVER}/stock_daily.parquet' join sessions s using(trade_date)
    left join b using(n,ts_code)
    left join (select trade_date,ts_code,buy_sm_amount,sell_sm_amount
               from '{SILVER}/stock_moneyflow.parquet'
               where trade_date between '20140101' and '20231231') using(trade_date,ts_code)
    where trade_date between '20140101' and '20231231' and code_board(ts_code) is not null
    """)
    market = db.sql("""
        select n, product(m) over (order by n rows 59 preceding)-1 as r60
        from (select n,avg(gross) m from p group by n) order by n""").df()
    market.to_csv(WORK / "states.csv", index=False)
    for year in range(2014, 2024):
        first, last = sessions.loc[sessions.trade_date.str.startswith(str(year)), 'n'].agg(['min','max'])
        print("Computing", year, flush=True)
        db.execute(f"""
        create or replace temp table w as
        select * from (
        select n, ts_code, 1-gross j, (high-close)/nullif(high-low,0) l,
          case when count(gross) over shock=3 then product(gross) over shock-1 end d,
          case when count(net) over shock=3 and count(net) over base=20 then
            sum(net) over shock/nullif(sum(total) over shock,0)
            -sum(net) over base/nullif(sum(total) over base,0) end f,
          case when count(gross) over base=20 then product(gross) over base-1 end past,
          stddev_samp(gross) over base sigma,
          case when count(amount) over base=20 then avg(amount) over base end liq,
          case when count(turnover_rate) over base=20 then avg(turnover_rate) over base end turn,
          lag(close,3) over a price, lag(pe_ttm,3) over a pe, lag(pb,3) over a book,
          case when lead(n) over a=n+1 then lead(open/nullif(pre_close,0)) over a-1 end gap,
          case when lead(n) over a=n+1 then lead(close/nullif(open,0)) over a end p1,
          case when lead(n,2) over a=n+2 then lead(gross,2) over a end g2,
          case when lead(n,3) over a=n+3 then lead(gross,3) over a end g3,
          case when lead(n,5) over a=n+5 then lead(gross,4) over a*lead(gross,5) over a end g45
        from p where n between {first-22} and {last+5}
        window a as (partition by ts_code order by n),
               shock as (partition by ts_code order by n range between 2 preceding and current row),
               base as (partition by ts_code order by n range between 22 preceding and 3 preceding)
        ) where n between {first} and {last}
        """)
        cols = ", ".join(f"(sum({k}) over peers-{k})/nullif(count({k}) over peers-1,0) ref_{k}"
                         for k in ["d","y1","y3","y5"])
        db.execute(f"""
        copy (
          with grp as (
            select w.*, code_board(w.ts_code) board,b.circ_mv mv,
              case when frac<=.05 then 5 when frac<=.10 then 10 when frac<=.20 then 20
                   when frac<=.50 then 50 else 100 end bucket,
              p1-1 y1, p1*g2*g3-1 y3, p1*g2*g3*g45-1 y5
            from w join b on w.ts_code=b.ts_code and w.n=b.n+1 where b.circ_mv is not null
          ), rel as (
            select *, {cols} from grp window peers as (partition by n,board,bucket)
          )
          select n,ts_code,board,bucket,price,mv,liq,turn,sigma,past, ref_d-d h,j,l,f,
            1/pe e,book/pe r,gap,y1,y3,y5,y1-ref_y1 a1,y3-ref_y3 a3,y5-ref_y5 a5,
            case when y3 is not null then (least(p1,p1*g2,p1*g2*g3)<=.95)::int end tail,
            ((y3-ref_y3)>=(ref_d-d)/2)::int repair
          from rel where d<0 and d<ref_d and pe>0 and book>0 and price is not null
          and past is not null and turn is not null and liq is not null and f is not null
          and j is not null and l is not null order by n,ts_code
        ) to '{WORK.as_posix()}/{year}.parquet' (format parquet)
        """)
    db.close()



def calendar():
    cal = pd.DataFrame(index=pd.RangeIndex(len(DATES), name="n"))
    cal["date"] = pd.to_datetime(DATES)
    cal["year"] = cal.date.dt.year
    cal["month"] = cal.date.dt.strftime("%Y%m")
    cal["r60"] = pd.read_csv(WORK / "states.csv", index_col="n").r60
    weak = cal.r60 <= -.10
    cal["state"] = np.select([weak, cal.r60 >= .10], ["weak", "strong"], "mid")
    cal["episode"] = (weak & ~weak.shift(fill_value=False)).cumsum().where(weak)
    return cal


def read_panel(cal, work=WORK, cap=20):
    pieces, opportunities = [], []
    for year in range(2014, 2024):
        x = pd.read_parquet(work / f"{year}.parquet")
        for k, group in [(str(j), x[x.bucket == j]) for j in [5,10,20,50,100]] + [
                ("bottom10", x[x.bucket <= 10]), ("bottom20", x[x.bucket <= 20])]:
            opportunities.append(dict(year=year, bucket=k, days=group.n.nunique(),
                                      names=group.ts_code.nunique(), slots=len(group)))
        pieces.append(x[x.bucket <= cap].copy())
    z = pd.concat(pieces, ignore_index=True).sort_values(["n", "ts_code"]).reset_index(drop=True)
    z["date"] = z.n.map(cal.date)
    return z, opportunities


def ranks(z, cols):
    g = z.groupby("n", sort=False)
    return (g[cols].rank() - .5).div(g.n.transform("size"), axis=0) * 2 - 1


def train(x, y, day, penalty=.01):
    t = pd.DataFrame(np.column_stack((x, y)))
    grouped = t.groupby(day)
    within = (t - grouped.transform("mean")).to_numpy()
    w = 1.0 / (grouped[0].transform("size").to_numpy() * grouped.ngroups)
    cov = (within.T * w) @ within
    return np.linalg.solve(cov[:-1, :-1] + penalty*np.eye(x.shape[1]), cov[:-1, -1])


def fit(z, cal):
    v = ranks(z, ["h","j","l","e","r","f"])
    v["q"] = (v.e + v.r)*.5
    v["fq"] = v.f * v.q
    x, y, days = v[FEATURES].to_numpy(), z.a3.to_numpy(), z.n.to_numpy()
    scores = np.full((len(z), len(MODELS)), np.nan)
    folds = []
    for start in pd.date_range("2016-01-01", "2023-07-01", freq="6MS"):
        first = cal.date.searchsorted(start)
        match = ((z.date >= start - pd.DateOffset(months=20)).to_numpy()
                 & (days+3 < first) & ~np.isnan(y))
        test = (days >= first) & (days < cal.date.searchsorted(start + pd.DateOffset(months=6)))
        row = dict(start=str(start.date()), train_days=len(np.unique(days[match])),
                   train_slots=int(match.sum()), predicted=int(test.sum()))
        for i, (model, p) in enumerate(MODELS.items()):
            beta = np.ones(1) if model == "H" else train(x[match,:p], y[match], days[match])
            scores[test,i] = x[test,:p] @ beta
            row[model] = dict(zip(FEATURES[:p], beta.tolist()))
        folds.append(row)
    z["q"] = v.q
    z["xf"] = v.f
    z[list(MODELS)] = scores
    return z.loc[z.date.dt.year>=2016].copy(), folds


def interval(x, months):
    x = x.dropna()
    u = (x-x.mean()).groupby(months).sum()
    m = len(u)
    se = np.sqrt(m/(m-1) * (u**2).sum())/len(x) if m>1 else np.nan
    return [x.mean(), x.mean()-1.96*se, x.mean()+1.96*se]


def summarize(z, cal, folds, opportunities, *, run="r57", work=WORK, extra=()):
    d = cal[cal.year>=2016].copy()
    d["candidates"] = z.groupby("n").size().reindex(d.index, fill_value=0)
    d["locked"] = d.candidates >= 10
    d["mature"] = d.index + 3 < len(cal)
    d["common"] = d.locked & d.mature
    measure = OUTCOMES + RISK + ["q","xf","h", *extra]
    top = {}
    ic_sample = z[z.a3.notna()]
    ic_ranks = ic_sample.groupby("n")[[*MODELS,"a3"]].rank()
    day = ic_sample.n
    centered = ic_ranks - ic_ranks.groupby(day).transform("mean")
    norm = np.sqrt((centered**2).groupby(day).sum())
    corr = centered.mul(centered.a3,axis=0).groupby(day).sum().div(norm).div(norm.a3,axis=0)
    pool = z.groupby("n")[["y3","a3"]].mean()
    d = d.join(pool.add_prefix("pool_"))
    for k in MODELS:
        d[k+"_ic"] = corr[k]
        matured = d[k+"_ic"].shift(3)
        if run == "r67":
            # Last sixty valid non-weak readings known on the original clock.
            online = matured.dropna().rolling(60)
            stamp = d.index[matured.notna()].to_numpy()
            ix = np.searchsorted(stamp,d.index,side="right")-1
            for key,series in [("_ic60",online.mean()),("_icir",online.mean()/online.std())]:
                d[k+key] = series.reset_index(drop=True).reindex(ix).to_numpy()
                d.loc[d.state=="weak",k+key] = np.nan
        else:
            online = matured.rolling(60, min_periods=60)
            d[k+"_ic60"] = online.mean()
            d[k+"_icir"] = online.mean()/online.std()
        chosen = z.groupby("n")[k].rank(ascending=False, method="first") <= 10
        a = z[chosen & z.n.map(d.locked)]
        top[k] = a
        by = a.groupby("n")
        stats = by[measure].mean()
        for col in OUTCOMES:
            stats[col] = stats[col].where(by[col].count()==10)
        d = d.join(stats.add_prefix(k+"_"))
        d["common"] &= d[[k+"_"+c for c in ["y3","a3","tail"]]].notna().all(axis=1)
        d[k+"_edge"] = d[k+"_y3"]-d.pool_y3
    for k, other, name in [("C","M","in"),("M","C","out")]:
        changed = top[k].loc[~top[k].index.isin(top[other].index)]
        d = d.join(changed.groupby("n")[measure].mean().add_prefix(name+"_"))
        d[name+"_count"] = changed.groupby("n").size().reindex(d.index,fill_value=0)
    for k in ["B","M"]:
        for col in ["y3","a3","tail"]:
            d["Cminus"+k+"_"+col] = d["C_"+col] - d[k+"_"+col]
    d.to_csv(work/"daily.csv")
    a = d[d.common]
    def report(g):
        result = dict(days=len(g), disagreements=int((g.in_count>0).sum()),
                      changes=int(g.in_count.sum()), episodes=g.episode.nunique())
        for prefix in [*MODELS,"in","out","pool","CminusB","CminusM"]:
            fields = [c for c in g if c.startswith(prefix+"_") and "_ic" not in c]
            result[prefix] = g[fields].mean().rename(lambda c:c[len(prefix)+1:]).to_dict()
        return result
    aux = {}
    for col in ["gap","y1","y5","a1","a5"]:
        b = d[[k+"_"+col for k in MODELS]].dropna()
        aux[col] = dict(days=len(b), **b.mean().to_dict())
    common = a.index
    sizes = {}
    for name, mask in [("bottom5", z.bucket==5), ("bottom10", z.bucket<=10),
                       ("5to10", z.bucket==10), ("10to20", z.bucket==20), ("bottom20", z.bucket<=20)]:
        sizes[name] = {}
        for k, subset in dict(pool=z,**top).items():
            sub = subset[mask.loc[subset.index] & subset.n.isin(common)]
            means = sub.groupby("n")[["y3","a3","tail"]].mean()
            sizes[name][k] = dict(days=len(means), slots=len(sub), **means.mean().to_dict())
    ci = {k:interval(a["Cminus"+k+"_y3"],a.month) for k in ["B","M"]}
    summary = dict(opportunities=opportunities, folds=folds, both_positive=sum(
        row["C"].get("f",0)>0 and row["C"].get("fq",0)>0 for row in folds),
        counts=dict(days=len(d),locked=int(d.locked.sum()),mature_locked=int((d.mature & d.locked).sum()),
                    missing=int((d.locked & d.mature & ~d.common).sum())),
        full=report(a), late=report(a[a.year>=2022]), intervals=ci, auxiliary=aux,
        by_year={str(k):report(g) for k,g in a.groupby("year")},
        by_state={k:report(g) for k,g in a.groupby("state")}, by_size=sizes,
        IC={k:dict(days=d[k+"_ic"].count(),mean=d[k+"_ic"].mean(),
                   icir=d[k+"_ic"].mean()/d[k+"_ic"].std(),
                   rolling_mean=d[k+"_ic60"].mean(),rolling_icir=d[k+"_icir"].mean()) for k in MODELS})
    if run != "r57":
        summary.pop("both_positive")
        return summary, d
    path = HERE/"r57_results.json"
    path.write_text(pd.Series(summary).to_json(indent=2,double_precision=12),encoding="utf8")
    print(summary["counts"],summary["both_positive"],ci)
    print(a[[k+"_"+c for k in [*MODELS,"in","out"] for c in ["y3","a3","tail"]]].mean()*10000)


if __name__ == "__main__":
    import sys
    WORK.mkdir(parents=True, exist_ok=True)
    if "--reuse-features" not in sys.argv:
        features()
    cal = calendar()
    z, opp = read_panel(cal)
    z, folds = fit(z, cal)
    summarize(z, cal, folds, opp)
