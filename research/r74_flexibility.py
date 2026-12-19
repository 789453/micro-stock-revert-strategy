"""R74 v2. Within-report contrast with date-specific quality and flow effects."""
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits
from r57_rolling import HERE,SILVER,DATES,calendar,duckdb,np,pd
from r60_anchor import WORK as PREV
from r71_margin import circular_ci

WORK = HERE.parent/"scratch/r74"
CONTROL = "h j g r1 r2 l amp x v s price mv turn sigma liq past e r margin".split()
LABEL = ["gap","y1","y3","a3","tail"]


def build():
    db = duckdb.connect(config={"threads":8,"memory_limit":"18GB"})
    sessions = pd.DataFrame(dict(n=np.arange(len(DATES)),trade_date=DATES))
    db.register("sessions",sessions)
    db.execute(f"""
      create temp table flow as
        select n,ts_code,sum(sell_sm_amount-buy_sm_amount) over w net
        from '{SILVER}/stock_moneyflow.parquet' join sessions using(trade_date)
        where trade_date between '20140101' and '20231231'
        window w as (partition by ts_code order by n range between 2 preceding and current row)
        qualify count(sell_sm_amount-buy_sm_amount) over w=3
    """)
    db.execute(f"""
      create temp table opportunities as
        select z.*, (net>0)::int sell
        from '{PREV.as_posix()}/20??.parquet' z join flow using(n,ts_code)
        where z.bucket<=20 and ((net>0 and f>0) or (net<0 and f<0))
    """)
    db.execute(f"""
      copy (
        with financial as (
          select ts_code,ann_date,end_date,netdebt,roe_dt
          from '{SILVER}/stock_fina_indicator.parquet'
          where ann_date between '20140101' and '20231231' and right(end_date,4)='1231'
        ), eligible as (
          select z.n,z.ts_code,ann_date,end_date,netdebt,roe_dt
          from opportunities z join sessions t on t.n=z.n-3 join financial f
            on z.ts_code=f.ts_code and f.ann_date<t.trade_date and f.end_date<=t.trade_date
          qualify dense_rank() over(partition by z.n,z.ts_code order by end_date desc,ann_date desc)=1
        ), known as (
          select * from eligible qualify count(*) over(partition by n,ts_code)=1
        )
        select z.*,ann_date,end_date,(netdebt<=0 and roe_dt>0)::int quality
        from opportunities z join known using(n,ts_code)
        where netdebt is not null and roe_dt is not null order by n,ts_code
      ) to '{WORK.as_posix()}/design.parquet' (format parquet)
    """)
    db.close()


def groups(t,cols):
    return t.groupby(cols,sort=False).ngroup().to_numpy()


def restrict(t):
    t["cell"] = t.quality*10+t.sell
    t["report"] = groups(t,["ts_code","ann_date","end_date"])
    ranks = (t.groupby("n")[CONTROL].rank()-.5).div(t.groupby("n").n.transform("size"),axis=0)-.5
    day = t.groupby(["n","cell"]).size().unstack()
    a = t[t.n.isin(day.index[(day>=5).all(axis=1)])]
    counts = a.groupby(["report","sell"]).size().unstack()
    b = a.loc[a.report.isin(counts.index[(counts>=2).all(axis=1)]) & a[LABEL].notna().all(axis=1)]
    joint = b.groupby("n").cell.nunique()
    p = b[b.n.isin(joint[joint==4].index)].copy()
    return p,ranks.loc[p.index].to_numpy()


def absorb(x,ids,weights):
    # Update group coefficients on the small cross-tabulations. Evaluate
    # each pass's exact maximum change in observations, not group coefficients.
    ix = np.arange(len(x))
    projections,indicators = [],[]
    for g in ids:
        den = np.bincount(g,weights=weights)
        projections.append(csr_matrix((weights/den[g],(g,ix))))
        indicators.append(csr_matrix((np.ones(len(g)),(ix,g))))
    a = {(i,j):p@d for i,p in enumerate(projections) for j,d in enumerate(indicators) if i!=j}
    raw = [p@x for p in projections]
    beta = [np.zeros_like(t) for t in raw]
    for step in range(1,501):
        changes = []
        for i,r in enumerate(raw):
            new = r.copy()
            for j,b in enumerate(beta):
                if i!=j:
                    new -= a[i,j]@b
            changes.append(new-beta[i])
            beta[i] = new
        diff = changes[0][ids[0]]
        for k in range(1,len(ids)):
            diff += changes[k][ids[k]]
        if max(diff.max(),-diff.min())<1e-9:
            for b,g in zip(beta,ids):
                x -= b[g]
            return x,step
    return None,step


def fit(t,ctrl):
    weights = 1/t.groupby("n").n.transform("size").to_numpy()
    q,s = t.quality.to_numpy()[:,None],t.sell.to_numpy()[:,None]
    raw = np.column_stack([q*s,ctrl,ctrl*q,ctrl*s,t[LABEL].to_numpy(dtype=float)])
    ids = [groups(t,k) for k in [["report"],["n","board","bucket"],["n","quality"],["n","sell"]]]
    z,steps = absorb(raw,ids,weights)
    if z is None:
        return dict(steps=steps,estimated=False)
    x,y = z[:,:-len(LABEL)],z[:,-len(LABEL):]
    gram = x.T*weights
    rank = np.linalg.matrix_rank(x)
    if rank!=x.shape[1]:
        return dict(steps=steps,estimated=False,rank=rank)
    bread = np.linalg.inv(gram@x)
    coeff = bread@(gram@y)
    # Influence on first coefficient; two-way inclusion/exclusion.
    score = (weights*(x@bread[:,0]))[:,None]*(y-x@coeff)
    var = np.zeros(y.shape[1])
    for cols,sign in [(["ts_code"],1),(["month"],1),(["ts_code","month"],-1)]:
        g = groups(t,cols)
        totals = csr_matrix((np.ones(len(g)),(g,np.arange(len(g)))))@score
        var += sign*(totals**2).sum(axis=0)
    ans = dict(estimated=True,steps=steps,rank=rank)
    for j,k in enumerate(LABEL):
        a = coeff[0,j]
        se = np.sqrt(var[j]) if var[j]>0 else np.nan
        ans[k] = dict(effect=a,lo=a-1.96*se,hi=a+1.96*se)
    return ans


def profile(p):
    out = dict(days=p.n.nunique(),slots=len(p),names=p.ts_code.nunique())
    for cell,a in p.groupby("cell"):
        means = a.groupby("n")[LABEL+["y5"]].mean()
        out[f"{cell:02d}"] = dict(slots=len(a),days=len(means),names=a.ts_code.nunique(),
                                  y5_days=means.y5.count(),y5_slots=a.y5.count(),**means.mean().to_dict())
    if all(k in out for k in ["00","01","10","11"]):
        out["difference"] = {k:out["11"][k]-out["10"][k]-out["01"][k]+out["00"][k] for k in LABEL}
    return out


def run():
    p,x = restrict(pd.read_parquet(WORK/"design.parquet"))
    cal = calendar()
    for key in ["year","state","month"]:
        p[key] = p.n.map(cal[key])
    out = dict(full=profile(p),late=profile(p[p.year>=2022]))
    for key in ["year","state","bucket"]:
        out[key] = {str(k):profile(g) for k,g in p.groupby(key)}
    both = p[p.groupby("report").sell.transform("nunique")==2]
    out["two_sided"] = both.groupby("quality").agg(reports=("report","nunique"),
                                                   names=("ts_code","nunique")).to_dict("index")
    raw = p.groupby(["n","cell"]).a3.mean().unstack()
    raw.to_csv(WORK/"daily.csv")
    out["raw_ci"] = circular_ci(raw[11]-raw[10]-raw[1]+raw[0],len(DATES),7401)
    print(out["two_sided"],out["full"]["days"],len(p),flush=True)
    with threadpool_limits(limits=1):
        out["conditional"] = fit(p,x)
    (HERE/"r74_results.json").write_text(pd.Series(out).to_json(indent=2,double_precision=12)+"\n",
                                         encoding="utf8",newline="\n")
    print(out["conditional"],out["raw_ci"])


if __name__=="__main__":
    import sys
    WORK.mkdir(parents=True,exist_ok=True)
    if "--built" not in sys.argv:
        build()
    run()
