"""R62 v1. Ex-post comovement of a fixed signal, with calendar-clustered weak days."""
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def co_move(g):
    result = {"days":len(g), "mean":g.mean().to_dict(), "sd":g.std().to_dict()}
    for k in ["P","W"]:
        result[k] = dict(beta=g.Y.cov(g[k])/g[k].var(),corr=g.Y.corr(g[k]),
                         r2=g.Y.corr(g[k])**2,spread_sd=(g.Y-g[k]).std(),
                         spread_mean=(g.Y-g[k]).mean())
    result["variance"] = dict(total=g.Y.var(),peer=g.P.var(),
                              relative=g.A.var(),cross=2*g.A.cov(g.P))
    worst = g.sort_values("Y",kind="stable").head(int(np.ceil(.05*len(g))))
    result["worst"] = dict(days=len(worst),means=worst.mean().to_dict(),
                           peer_negative=(worst.P<0).mean(),pool_negative=(worst.W<0).mean())
    return result


def weak_groups(d, y):
    weak = d.index[d.state=="weak"]
    group = pd.Series(weak,index=weak).diff().gt(20).cumsum()
    rows = []
    for _,g in y.groupby(group):
        rows.append(dict(start=d.loc[g.index[0],"date"],end=d.loc[g.index[-1],"date"],
                         days=len(g),worst=g.Y.min(),net=g.Y.mean()-.003,**g.mean().to_dict()))
    a = pd.DataFrame(rows)[["Y","net","P","A","W"]]
    return dict(groups=rows,mean=a.mean().to_dict(),
                min_without_one=((a.sum()-a)/(len(a)-1)).min().to_dict())


def analyze(d):
    y = pd.DataFrame(dict(Y=d.C_y3, A=d.C_a3, P=d.C_y3-d.C_a3, W=d.pool_y3))[d.common]
    return dict(full=co_move(y),recent=co_move(y[d.year.loc[y.index]>=2022]),
                phases={str(i):co_move(y[(y.index-d.index[0])%3==i]) for i in range(3)},
                weak=weak_groups(d,y))


if __name__=="__main__":
    d = pd.read_csv(HERE.parent/"scratch/r61/daily.csv",index_col="n")
    s = analyze(d)
    (HERE/"r62_results.json").write_text(pd.Series(s).to_json(indent=2,double_precision=12),encoding="utf8")
    print(s["full"])
    print([(g["P"]["r2"],g["W"]["r2"]) for g in s["phases"].values()])
    print(s["weak"])

