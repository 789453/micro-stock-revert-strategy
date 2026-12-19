"""R66 v1. A support bound, not a trading backtest."""
from pathlib import Path
import math
import pandas as pd

HERE = Path(__file__).resolve().parent


def upper(n, k):
    if k == 0:
        return 0.0
    if k == n:
        return math.inf
    return math.sqrt(84*(n-1)*k/(n*(n-k)))


def minimum(n, target):
    return next(i for i in range(n+1) if upper(n,i)>=target)


def analyze(d):
    full = d[d.index+3<=d.index[-1]]
    phases = []
    for i in range(3):
        g = full[(full.index-d.index[0])%3==i]
        n,k = len(g),int(g.state.eq("weak").sum())
        phases.append(dict(phase=i,n=n,k=k,upper=upper(n,k),three=minimum(n,3),four=minimum(n,4)))
    dates = d.index[d.state.eq("weak")]
    group = pd.Series(dates,index=dates).diff().gt(20).cumsum()
    rows = []
    for _,g in d[d.common].groupby(group):
        rows.append(dict(first=g.date.iloc[0],last=g.date.iloc[-1],days=len(g),
                         M=g.M_y3.mean(),md=(g.M_y3-g.D_y3).mean(),mf=(g.M_y3-g.F_y3).mean(),
                         relative=g.M_a3.mean(),net=g.M_y3.mean()-.003,worst=g.M_y3.min()))
    x = pd.DataFrame(rows)[["M","md","mf","relative","net"]]
    return dict(phases=phases,groups=rows,group_mean=x.mean().to_dict(),
                min_without_one=((x.sum()-x)/(len(x)-1)).min().to_dict())


if __name__=="__main__":
    cols = ["n","date","state","common","M_y3","D_y3","F_y3","M_a3"]
    d = pd.read_csv(HERE.parent/"scratch/r65/daily.csv",usecols=cols,index_col="n")
    s = analyze(d)
    (HERE/"r66_results.json").write_text(pd.Series(s).to_json(indent=2,double_precision=12),encoding="utf8")
    print(s)

