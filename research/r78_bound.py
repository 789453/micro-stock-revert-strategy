"""R78 v1. An ex-post geometric upper bound, without a trading rule."""
from r57_rolling import HERE,calendar,np,pd
from r77_quota import WORK as PREV


def conditional(x):
    sd = np.std(x,ddof=1)
    return np.sqrt(84)*np.mean(x)/sd if sd>0 else None


def ceiling(lo,hi):
    n = len(lo)
    if hi.mean()<=0:
        return {"status":"no_positive_mean","upper":0.}
    if hi.min()>0 and lo.max()<=hi.min():
        return {"status":"common_positive","upper":None}

    def grad(t):
        return np.mean(lo*np.maximum(t*lo-1,0)+hi*np.minimum(t*hi-1,0))

    left,right = 0.,1.
    while grad(right)<0:
        right *= 2.
    for _ in range(100):
        mid = (left+right)/2
        if grad(mid)<0:
            left = mid
        else:
            right = mid
    t = (left+right)/2
    d = np.mean((1-np.clip(1.,t*lo,t*hi))**2)
    return {"status":"finite","distance2":d,"upper":np.sqrt(84*(n-1)/n*(1-d)/d)}


def describe(a,phase,cost):
    h,j = a.H_y3.to_numpy()-cost,a.J_y3.to_numpy()-cost
    lo,hi = np.minimum(h,j),np.maximum(h,j)
    result = ceiling(lo,hi)
    return dict(phase=phase,cost=cost,n=len(a),H=conditional(h),J=conditional(j),
                higher=conditional(hi),uplift=(hi-h).mean(),both_loss=(hi<0).mean(),
                both_tail=(hi<=-.05).mean(),**result)


def run():
    cal = calendar()
    d = pd.read_csv(PREV/"daily.csv",usecols=["n","H_y3","J_y3"])
    phase = (d.n-cal.date.searchsorted(pd.Timestamp("2016-01-01")))%3
    results = [describe(d[phase==p],p,c) for c in [.003,0.] for p in range(3)]
    (HERE/"r78_results.json").write_text(pd.Series(results).to_json(indent=2,double_precision=12)+"\n",
                                         encoding="utf8",newline="\n")
    print(pd.DataFrame(results).to_string(index=False))


if __name__=="__main__":
    run()
