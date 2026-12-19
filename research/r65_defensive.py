"""R65 v1. Frozen downside model versus two simple defensive controls."""
from r57_rolling import HERE, np, pd, OUTCOMES, interval

PREV = HERE.parent/"scratch/r64"
WORK = HERE.parent/"scratch/r65"
ARMS = ["D","F","M"]


def select(z):
    z = z.loc[z.bucket<=20].sort_values(["n","ts_code"]).copy()
    ranks = z.groupby("n")[["sigma","turn"]].rank()  # Common n cancels. Exact half-ranks retain ties.
    z["D"] = ranks.sigma
    z["F"] = (ranks.sigma+ranks.turn)/2
    values = {}
    for k in ["D","F"]:
        top = z[z.groupby("n")[k].rank(method="first")<=10]
        g = top.groupby("n")
        fields = OUTCOMES+["turn","sigma","past","h"]
        values[k] = g[fields].mean().where(g[fields].count()==10).add_prefix(k+"_")
    return values["D"].join(values["F"])


def describe(a):
    r = {"days":len(a)}
    for k in ARMS:
        fields = ["y3","a3","tail","utility","repair","turn","sigma","past","h"]
        r[k] = {v:a[k+"_"+v].mean() for v in fields}
        r[k]["es05"] = a[k+"_y3"].nsmallest(int(np.ceil(.05*len(a)))).mean()
    for k in ARMS[:2]:
        r["Mminus"+k] = {v:interval(a["M_"+v]-a[k+"_"+v],a.month)
                          for v in ["y3","a3","tail","utility"]}
    return r


def run():
    fields = ["n","ts_code","sigma","turn","past","h","bucket"]+OUTCOMES
    picks = pd.concat([select(pd.read_parquet(PREV/f"{y}.parquet",columns=fields))
                       for y in range(2016,2024)])
    d = pd.read_csv(PREV/"daily.csv",index_col="n").join(picks)
    d["original"] = d.common
    for k in ARMS:
        d["common"] &= d[[k+"_"+v for v in ["y3","a3","tail"]]].notna().all(axis=1)
        d[k+"_utility"] = d[k+"_y3"]-.05*d[k+"_tail"]
    d.to_csv(WORK/"daily.csv")
    a = d[d.common]
    s = dict(original=int(d.original.sum()), full=describe(a), late=describe(a[a.year>=2022]),
             by_year={str(k):describe(g) for k,g in a.groupby("year")},
             by_state={str(k):describe(g) for k,g in a.groupby("state")},aux={},phases={})
    for v in ["gap","y1","y5"]:
        h = a[[k+"_"+v for k in ARMS]].dropna()
        s["aux"][v] = dict(days=len(h),**h.mean().to_dict())
    for i in range(3):
        t = a[(a.index-d.index[0])%3==i]
        p = {"days":len(t)}
        for k in ARMS:
            y = t[k+"_y3"]
            p[k] = dict(gross=np.sqrt(84)*y.mean()/y.std(),after30=np.sqrt(84)*(y.mean()-.003)/y.std(),
                        mean=y.mean(),sd=y.std(),worst=y.min())
        s["phases"][str(i)] = p
    (HERE/"r65_results.json").write_text(pd.Series(s).to_json(indent=2,double_precision=12),encoding="utf8")
    print(s["full"],s["late"],s["by_state"]["weak"],s["phases"])


if __name__=="__main__":
    WORK.mkdir(parents=True,exist_ok=True)
    run()
