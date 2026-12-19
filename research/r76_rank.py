"""R76 v2. Local purchase value and upper/lower Spearman decomposition."""
from r57_rolling import HERE,DATES,calendar,np,pd
from r73_transfer import WORK as PREV,PRIMARY,AUX,RET
from r71_margin import circular_ci

WORK = HERE.parent/"scratch/r76"
ARM = ["H","H2","M","L2","L"]
PAIRS = dict(P=("H","M"),V=("M","L"),U=("H","H2"),Z=("L2","L"))


def position(r,n):
    mid = (n-10)//2
    return np.select([r<10,r<20,(r>=mid)&(r<mid+10),r>=n-10,r>=n-20],
                     ["H","H2","M","L","L2"],default="other")


def spearman(z):
    z = z[z.a3.notna()]
    r = z.groupby("n")[["B","a3"]].rank()
    r = r-r.groupby(z.n).transform("mean")
    norm = np.sqrt((r*r).groupby(z.n).sum().prod(axis=1))
    joint = (r.B*r.a3).div(z.n.map(norm))
    return pd.DataFrame(dict(front=joint.where(r.B>0,0),back=joint.where(r.B<0,0),
                             IC=joint)).groupby(z.n).sum(min_count=1).where(norm.gt(0),axis=0)


def evaluate(z):
    z = z.sort_values(["n","B","ts_code"],ascending=[True,False,True]).reset_index(drop=True)
    group = z.groupby("n")
    z["size"] = group.n.transform("size")
    z["pos"] = position(group.cumcount(),z["size"])
    z = z[z["size"]>=50]
    a = z[z.pos!="other"].copy()
    stats = a.groupby(["n","pos"])[RET]
    means = stats.mean().unstack()
    counts = stats.count().unstack()
    full = counts[PRIMARY].eq(10).all(axis=1)
    for k in AUX:
        means.loc[~counts[k].eq(10).all(axis=1),k] = np.nan
    means = means.loc[full]
    means.columns = [v+"_"+k for k,v in means.columns]
    t = means.join(spearman(z))
    t["asymmetry"] = t.back-t.front
    for metric in PRIMARY:
        for k,(i,j) in PAIRS.items():
            t[k+"_"+metric] = t[i+"_"+metric]-t[j+"_"+metric]
        t["VP_"+metric] = t["V_"+metric]-t["P_"+metric]
    a = a[a.n.isin(t.index)]
    return t,a


def profile(t):
    return dict(days=len(t),**t.mean().to_dict(),**{k+"_days":t["H_"+k].count() for k in AUX})


def run():
    WORK.mkdir(parents=True,exist_ok=True)
    t,a = evaluate(pd.read_parquet(PREV/"scored.parquet"))
    cal = calendar()
    t.to_csv(WORK/"daily.csv")
    start = cal.date.searchsorted(pd.Timestamp("2016-01-01"))
    sub = t.rename(index=lambda i:i-start)
    out = dict(full=profile(t),late=profile(t[t.index.map(cal.year)>=2022]),
               leave={str(y):profile(t[t.index.map(cal.year)!=y]) for y in range(2016,2024)},
               ci={k:circular_ci(sub[k],len(DATES)-start,7601) for k in
                   ["P_a3","V_a3","U_a3","Z_a3","VP_a3","asymmetry"]},
               exposure={k:dict(slots=len(g),names=g.ts_code.nunique(),bucket=g.bucket.value_counts().to_dict())
                         for k,g in a.groupby("pos")})
    for key in ["year","state"]:
        out[key] = {str(k):profile(g) for k,g in t.groupby(t.index.map(cal[key]))}
    (HERE/"r76_results.json").write_text(pd.Series(out).to_json(indent=2,double_precision=12)+"\n",
                                         encoding="utf8",newline="\n")
    print(out["full"],out["ci"])


if __name__=="__main__":
    run()
