"""R69 v1. Attribute quoted returns through the first possible sale clock."""
from r57_rolling import DATES, HERE, SILVER, np, pd, duckdb, calendar, read_panel, interval
from r58_timing import B, predict
from r64_cashflow import WORK as PRIOR

WORK = HERE.parent/"scratch/r69"
PARTS = ["gap","buy_day","to_next_open","first_sale","after_open","y3"]


def components(a, gap2, y):
    e = (1+a)*(1+gap2)-1
    return e-a,e,y-e


def recover():
    cal = calendar()
    raw, _ = read_panel(cal, PRIOR)
    cols = [k for k in B if k not in ["e","r"]]+["amp","s","e","r","margin"]
    z, _ = predict(raw,cal,dict(M=cols),cashflow_test=True)
    ranks = z.groupby("n")[["sigma","turn"]].rank()
    z["F"] = -(ranks.sigma+ranks.turn)/2
    selected = []
    for k in ["M","F"]:
        locked = z.groupby("n")[k].rank(ascending=False,method="first")<=10
        a = z.loc[locked,["n","ts_code","gap","y1","y3"]].copy()
        a["arm"] = k
        selected.append(a)
    picks = pd.concat(selected)
    sessions = pd.DataFrame(dict(n=np.arange(len(DATES)),trade_date=DATES))
    db = duckdb.connect(config={"threads":6})
    db.register("sessions",sessions)
    db.register("picks",picks)
    out = db.sql(f"""
        select p.*, q.gap2 from picks p left join (
            select n,ts_code,open::double/nullif(pre_close,0)-1 gap2
            from '{SILVER}/stock_daily.parquet' join sessions using(trade_date)
            where trade_date between '20140101' and '20231231'
        ) q on p.ts_code=q.ts_code and p.n+2=q.n
        order by p.n,p.arm,p.ts_code
    """).df()
    db.close()
    out.to_parquet(WORK/"locked.parquet")
    return out


def report(a):
    return dict(days=len(a),M={v:a["M_"+v].mean() for v in PARTS},
                F={v:a["F_"+v].mean() for v in PARTS},
                diff={v:interval(a["M_"+v]-a["F_"+v],a.month) for v in PARTS})


if __name__=="__main__":
    WORK.mkdir(exist_ok=True,parents=True)
    out = recover().rename(columns={"y1":"buy_day"})
    out["to_next_open"],out["first_sale"],out["after_open"] = components(
        out.buy_day.astype(float),out.gap2,out.y3.astype(float))
    old = pd.read_csv(HERE.parent/"scratch/r65/daily.csv",index_col="n",
                      usecols=["n","year","date","month","common","state"])
    daily = old[old.common].copy()
    for arm in ["M","F"]:
        g = out[out.arm==arm].groupby("n")[PARTS]
        daily = daily.join(g.mean().where(g.count()==10).add_prefix(arm+"_"))
    a = daily.dropna(subset=[k+"_"+v for k in ["M","F"] for v in PARTS])
    a.to_csv(WORK/"daily.csv")
    s = dict(excluded=len(daily)-len(a),full=report(a),late=report(a[a.year>=2022]),
             weak=report(a[a.state=="weak"]),by_year={str(y):report(b) for y,b in a.groupby("year")})
    (HERE/"r69_results.json").write_text(pd.Series(s).to_json(indent=2,double_precision=12),encoding="utf8")
    print(s["excluded"],s["full"],s["weak"],s["late"])
