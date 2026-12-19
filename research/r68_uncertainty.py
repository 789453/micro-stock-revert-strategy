"""R68 v1. Simultaneous conditional upper bands from synchronized month blocks."""
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ANNUAL = np.sqrt(84)
COST = .003


def block_counts():
    starts = np.random.default_rng(6801).integers(96,size=(10000,32))
    months = (starts[:,:,None]+np.arange(3))%96
    return np.stack([np.bincount(row.ravel(),minlength=96) for row in months])


def readings():
    names,groups = [],[]
    for number in [57,58,60,61,64,65,67]:
        arms = "DFM" if number==65 else "HBMC"
        cols = ["n","date","common"]+[k+"_y3" for k in arms]
        d = pd.read_csv(HERE.parent/f"scratch/r{number}/daily.csv",usecols=cols,index_col="n",
                        parse_dates=["date"])
        month = (d.date.dt.year-2016)*12+d.date.dt.month-1
        for arm in arms:
            for phase in range(3):
                mask = d.common & ((d.index-d.index[0])%3==phase)
                y = d.loc[mask,arm+"_y3"]
                names.append(dict(version=f"R{number}",arm=arm,phase=phase,n=len(y),
                                  mean=y.mean(),sd=y.std(),worst=y.min(),gross=ANNUAL*y.mean()/y.std(),
                                  adjusted=ANNUAL*(y.mean()-COST)/y.std(),
                                  required3=COST+3*y.std()/ANNUAL,required4=COST+4*y.std()/ANNUAL))
                groups.append([np.bincount(month[mask],weights=w,minlength=96)
                               for w in (None,y,y**2)])
    return pd.DataFrame(names),np.array(groups)


def band(table, moments):
    counts = block_counts()
    n,sy,ss = [counts@moments[:,i,:].T for i in range(3)]
    if (n<2).any():
        return None
    variance = (ss-sy**2/n)/(n-1)
    if (variance<=0).any():
        return None
    star = ANNUAL*(sy/n-COST)/np.sqrt(variance)
    se = star.std(axis=0,ddof=1)
    if not np.all(np.isfinite(se)&(se>0)):
        return None
    error = (table.adjusted.to_numpy()-star)/se
    q = np.quantile(error.max(axis=1),.95,method="linear")
    table["se"] = se
    table["upper"] = table.adjusted+q*se
    return q


if __name__=="__main__":
    t,m = readings()
    q = band(t,m)
    summary = dict(critical=q,arms=len(t)//3,series=len(t),
                   max_adjusted=t.adjusted.max(),max_gross=t.gross.max(),
                   max_upper=t.upper.max() if q is not None else None,
                   best_min_adjusted=t.groupby(["version","arm"]).adjusted.min().max(),
                   rows=t.to_dict("records"))
    (HERE/"r68_results.json").write_text(pd.Series(summary).to_json(indent=2,double_precision=12),encoding="utf8")
    print({k:v for k,v in summary.items() if k!="rows"})
    print(t.sort_values("adjusted").tail(5).to_string(index=False))
    if q is not None:
        print(t.sort_values("upper").tail(4).to_string(index=False))

