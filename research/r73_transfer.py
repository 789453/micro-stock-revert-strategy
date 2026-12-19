"""R73 v2. Train in nested calendar windows. Only the outer evaluation sees future prices."""
from r57_rolling import HERE, DATES, calendar, np, pd, read_panel
from r64_cashflow import WORK as PREV
from r71_margin import circular_ci
from threadpoolctl import threadpool_limits

WORK = HERE.parent/"scratch/r73"
RAW = "h j l g r1 r2 amp v x s f price mv liq turn sigma e r margin cash debt".split()
INTERACT = "v s f sigma turn cash debt".split()
PRIMARY = ["y3","a3","tail"]
AUX = ["gap","y1","y5"]
RET = PRIMARY+AUX


def design(z):
    x = (z.groupby("n")[RAW].rank()-.5).div(z.groupby("n").n.transform("size"),axis=0)-.5
    x["square"], x["cube"] = x.h**2, x.h**3
    for k in INTERACT:
        x["h_"+k] = x.h*x[k]
    return x


def windows(cal):
    for start in pd.date_range("2016-01-01","2023-07-01",freq="6MS"):
        lo, mid, at, end = [int(cal.date.searchsorted(start+pd.DateOffset(months=j))) for j in [-20,-10,0,6]]
        yield start.strftime("%Y%m"),lo,mid,at,end


def ridge(x, target, n):
    xc = x-x.groupby(n).transform("mean")
    yc = target-target.groupby(n).transform("mean")
    w = 1/(n.nunique()*n.groupby(n).transform("size").to_numpy())
    mat = xc.to_numpy()
    gram = mat.T*w
    coef = np.linalg.solve(gram@mat+.001*np.eye(mat.shape[1]), gram@yc.to_numpy())
    return coef, yc-mat@coef


def within(t):
    g = t.groupby("ts_code")
    x = t.p-g.p.transform("mean")
    y = t.u-g.u.transform("mean")
    den = (x*x).groupby(t.ts_code).sum()
    num = (x*y).groupby(t.ts_code).sum()
    good = (g.size()>=20)&(g.month.nunique()>=4)&(den>0)
    stats = pd.DataFrame(dict(b=num[good]/den[good],pmean=g.p.mean()[good],den=den[good]))
    return stats, pd.DataFrame(dict(ts_code=t.ts_code,x=x,y=y))


def transfer(b, rows, eligible):
    w = rows.loc[rows.ts_code.isin(eligible)&rows.ts_code.isin(b.index)]
    count = w.ts_code.nunique()
    if count<30:
        return dict(count=count, num=np.nan,den=np.nan,coef=np.nan)
    a, y = w.x.to_numpy(),w.y.to_numpy()
    h = w.ts_code.map(b).to_numpy()*a
    h = h-a*(a@h)/(a@a)
    y = y-a*(a@y)/(a@a)
    num,den = h@y,h@h
    if den<=1e-12:
        return dict(count=count,num=np.nan,den=np.nan,coef=np.nan)
    return dict(count=count,num=num,den=den,coef=num/den)


def estimate(z,x,lo,end):
    t = z.loc[(z.n>=lo)&(z.n+3<end)&z.a3.notna(),["n","ts_code","month","a3"]].copy()
    if t.n.nunique()<60:
        return None
    coef,t["u"] = ridge(x.loc[t.index],t.a3,t.n)
    t["p"] = x.loc[t.index,"h"]
    slope,rows = within(t)
    return coef,slope,rows,t.n.nunique()


def rolling(z,x,cal):
    out, folds = [], []
    for start,lo,mid,at,end in windows(cal):
        row = dict(start=start,train=DATES[lo],second=DATES[mid],last=DATES[end-1],signed=False)
        folds.append(row)
        first, second, full = [estimate(z,x,i,j) for i,j in [(lo,mid),(mid,at),(lo,at)]]
        if first is None or second is None or full is None:
            continue
        tau = transfer(first[1].b,second[2],second[1].index)
        row.update(inner=tau,train_days=[t[-1] for t in [first,second,full]])
        if not np.isfinite(tau["coef"]):
            continue
        coef,stats = full[:2]
        lam = float(np.clip(tau["coef"],0,1))
        avg = (stats.b*stats.den).sum()/stats.den.sum()
        hold = z[(z.n>=at)&(z.n<end)&z.ts_code.isin(stats.index)].copy()
        hold["p"] = x.loc[hold.index,"h"]
        hold["B"] = x.loc[hold.index].to_numpy()@coef
        scale = lam*(hold.p-hold.ts_code.map(stats.pmean))
        hold["D"] = hold.B+scale*avg
        hold["C"] = hold.B+scale*hold.ts_code.map(stats.b)
        row.update(signed=True, shrink=lam, common_b=avg,stocks=len(stats))
        hold["start"],hold["end"] = start,end
        out.append(hold)
        # No feedback path from the future diagnostic to scores or pool membership.
        t = hold[(hold.n+3<end)&hold.a3.notna()].copy()
        t["u"] = t.a3-t.B
        t["u"] -= t.groupby("n").u.transform("mean")
        future,rows = within(t)
        row["outer"] = transfer(stats.b,rows,future.index)
    return pd.concat(out,ignore_index=True),folds


def summary(d, arms):
    cols = [k+"_"+v for k in arms+["pool"] for v in RET]
    return dict(days=len(d), candidates=d["size"].sum(), different=int(d.swaps.gt(0).sum()),
                changed=d.swaps.sum(), **d[cols].mean().to_dict(),
                **{k+"_days":d[arms[0]+"_"+k].count() for k in AUX},
                **{k+"_ic":d[k+"_ic"].mean() for k in arms},
                **{k+"_icir":d[k+"_ic"].mean()/d[k+"_ic"].std() for k in arms})


def evaluate(z,folds,cal,work,seed,arms=("B","D","C")):
    arms = list(arms)
    sign = z.loc[z.n+3<z.end].sort_values(["n","ts_code"]).reset_index(drop=True)
    sign.loc[sign.n+5>=sign.end,"y5"] = np.nan
    choices = sign.groupby("n")[arms].rank(ascending=False,method="first")<=10
    d = sign.groupby("n").size().rename("size").to_frame()
    d = d.join(sign.groupby("n")[RET].mean().add_prefix("pool_"))
    counts = {}
    for k in arms:
        g = sign[choices[k]].groupby("n")
        d = d.join(g[RET].mean().add_prefix(k+"_"))
        counts[k] = g[RET].count()
    ok = pd.concat([c[PRIMARY].eq(10).all(axis=1) for c in counts.values()],axis=1).all(axis=1)
    for j in AUX:
        complete = pd.concat([c[j].eq(10) for c in counts.values()],axis=1).all(axis=1)
        d.loc[~complete,[k+"_"+j for k in arms]] = np.nan
    d = d.loc[ok].copy()
    valid = sign.n.isin(d.index)
    eligible = valid & sign.a3.notna()
    stamp = sign.loc[eligible,"n"]
    ranks = sign.loc[eligible].groupby("n")[arms+["a3"]].rank()
    v = ranks-ranks.groupby(stamp).transform("mean")
    norm = np.sqrt((v*v).groupby(stamp).sum())
    d = d.join(v[arms].mul(v.a3,axis=0).groupby(stamp).sum().div(norm.a3,axis=0).div(norm[arms]).add_suffix("_ic"))
    for row,(_,lo,mid,at,end) in zip(folds,windows(cal)):
        hist = d.loc[(d.index>=lo)&(d.index+3<at)]
        row["previous_ic"] = {k:hist[k+"_ic"].mean() if hist[k+"_ic"].count()>=60 else None for k in arms}
        row["days"] = int(((d.index>=at)&(d.index<end)).sum())
    counts_by = {}
    for key in arms+["in","out","pool"]:
        chosen = {"in":choices.C&~choices.D,"out":choices.D&~choices.C,
                  "pool":valid}.get(key,choices.get(key))
        a = sign[valid&chosen]
        counts_by[key] = dict(names=a.ts_code.nunique(),slots=len(a),days=a.n.nunique(),
                              buckets=a.bucket.value_counts().to_dict(),
                              **a.groupby("n")[PRIMARY].mean().mean().to_dict())
        if key=="in":
            d["swaps"] = (choices.C&~choices.D).groupby(sign.n).sum()
    d.to_csv(work/"daily.csv")
    local = sign.loc[valid,["n","ts_code","bucket",*arms,*RET]].copy()
    local["picked"] = choices[valid].apply(lambda t:t.astype(int)).to_numpy()@2**np.arange(len(arms))
    local.to_parquet(work/"scored.parquet",index=False)
    offset = cal.date.searchsorted(pd.Timestamp("2016-01-01"))
    out = dict(full=summary(d,arms),late=summary(d[d.index.map(cal.year)>=2022],arms),counts=counts_by,
               different=summary(d[d.swaps>0],arms),folds=folds,eligible_days=int((counts["C"].index.size)),
               ten_days=int((sign.groupby("n").size()>=10).sum()))
    for key in ["year","state"]:
        out[key] = {str(s):summary(g,arms) for s,g in d.groupby(d.index.map(cal[key]))}
    for k in [i for i in arms if i!="C"]:
        delta = d.C_a3-d[k+"_a3"]
        delta.index = delta.index-offset
        out["C_"+k+"_ci"] = circular_ci(delta,len(DATES)-offset,seed)
    return out


def pooled(folds,remove=None):
    valid = [f["outer"] for f in folds if f["signed"] and int(f["start"][:4])!=remove
             and np.isfinite(f["outer"]["coef"])]
    if valid:
        return sum(t["num"] for t in valid)/sum(t["den"] for t in valid)
    return np.nan


def run():
    WORK.mkdir(parents=True,exist_ok=True)
    cal = calendar()
    z,_ = read_panel(cal,PREV)
    z["month"] = z.n.map(cal.month)
    with threadpool_limits(limits=1):
        pred,folds = rolling(z,design(z),cal)
        out = evaluate(pred,folds,cal,WORK,7301)
    out.update(outer=pooled(folds),leave={str(y):pooled(folds,y) for y in range(2016,2024)})
    (HERE/"r73_results.json").write_text(pd.Series(out).to_json(indent=2,double_precision=12)+"\n",
                                         encoding="utf8",newline="\n")
    print(out["full"],out["C_D_ci"],out["outer"],out["leave"])


if __name__=="__main__":
    run()
