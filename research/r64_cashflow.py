"""R64 v1. Point-in-time annual cash-flow coverage versus downside selection."""
import r57_rolling as base
from r57_rolling import DATES, HERE, SILVER, np, pd, duckdb
from r58_timing import B, phases, predict
from r60_anchor import WORK as PREVIOUS

WORK = HERE.parent / "scratch/r64"


def extend():
    WORK.mkdir(exist_ok=True,parents=True)
    db = duckdb.connect(config={"threads":8,"memory_limit":"18GB"})
    sessions = pd.DataFrame(dict(n=np.arange(len(DATES)),trade_date=DATES))
    db.register("sessions",sessions)
    db.execute(f"""
        create temp table financial as
        select ts_code,ann_date,end_date,ocf_to_debt,debt_to_assets
        from '{SILVER}/stock_fina_indicator.parquet'
        where ann_date between '20140101' and '20231231' and right(end_date,4)='1231'
    """)
    for year in range(2014,2024):
        # Resolve the maximum public (year-end, disclosure) before assessing eligibility.
        db.execute(f"""
            copy (
              with eligible as (
                select z.n, z.ts_code, f.end_date, f.ann_date, f.ocf_to_debt cash,
                       f.debt_to_assets debt
                from '{PREVIOUS.as_posix()}/{year}.parquet' z join sessions t on t.n=z.n-3
                join financial f on f.ts_code=z.ts_code and f.ann_date<t.trade_date
                                and f.end_date<=t.trade_date
                qualify dense_rank() over(partition by z.n,z.ts_code
                        order by f.end_date desc, f.ann_date desc)=1
              ), known as (
                select * from eligible qualify count(*) over(partition by n,ts_code)=1
              )
              select z.*,cash,debt from '{PREVIOUS.as_posix()}/{year}.parquet' z
              join known using(n,ts_code) where cash is not null and debt is not null
              order by n,ts_code
            ) to '{WORK.as_posix()}/{year}.parquet' (format parquet)
        """)
    db.close()


def run():
    cal = base.calendar()
    z,opp = base.read_panel(cal,WORK)
    b = [k for k in B if k not in ["e","r"]]+["amp","s","e","r","margin"]
    z,folds = predict(z,cal,dict(B=b,M=b,C=b+["qc"]),{"C":{"qc":1}},cashflow_test=True)
    signed = pd.Series(False,index=cal.index)
    for row in folds:
        start = pd.Timestamp(row["start"])
        if row["train_days"]>=60:
            signed |= cal.date.between(start,start+pd.DateOffset(months=6),inclusive="left")
    approved = cal.loc[(cal.year<2016)|signed]
    s,d = base.summarize(z,approved,folds,opp,run="r64",work=WORK,extra=["qc"])
    for k in base.MODELS:
        d[k+"_utility"] = d[k+"_y3"]-.05*d[k+"_tail"]
    d.to_csv(WORK/"daily.csv")
    a = d[d.common]
    s["utility"] = {k:a[k+"_utility"].mean() for k in base.MODELS}
    s["utility_intervals"] = {i+j:base.interval(a[i+"_utility"]-a[j+"_utility"],a.month)
                              for i,j in [("C","M"),("M","B"),("C","B")]}
    s["late_utility_delta"] = (a.C_utility-a.M_utility)[a.year>=2022].mean()
    s["phases"] = phases(d.reindex(cal.index[cal.year>=2016],fill_value=False))
    (HERE/"r64_results.json").write_text(pd.Series(s).to_json(indent=2,double_precision=12),encoding="utf8")
    print(s["counts"],s["intervals"],s["full"]["days"],s["utility_intervals"])
    print({key:s["full"][key]["y3"] for key in [*base.MODELS,"in","out"]})


if __name__=="__main__":
    import sys
    if "--reuse-features" not in sys.argv:
        extend()
    run()

