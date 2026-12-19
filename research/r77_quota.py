"""R77 v1. Same-board and same-size replacements without future-dependent refill."""
from r57_rolling import HERE,BOARD_MACRO,DATES,calendar,duckdb,np,pd
from r71_margin import circular_ci
from r73_transfer import WORK as PREV
from r76_rank import WORK as DATES76

WORK = HERE.parent/"scratch/r77"
COL = ["y3","a3","tail","peer"]


def lock(z):
    z = z.sort_values(["n","B","ts_code"],ascending=[True,False,True]).reset_index(drop=True)
    rank = z.groupby("n").cumcount()
    layers = [z.n,z.board,z.bucket]
    head = rank<10
    next10 = (rank>=10)&(rank<20)
    count = head.groupby(layers).transform("sum")
    within = z.groupby(layers).cumcount()
    repl = ~head & (within < 2*count)
    return dict(H=z[head],H2=z[next10],J=z[repl].assign(shared=next10[repl]))


def profile(d):
    return dict(days=len(d),**d.mean().to_dict())


def run():
    WORK.mkdir(parents=True,exist_ok=True)
    cal = calendar()
    db = duckdb.connect()
    db.execute(BOARD_MACRO)
    z = db.sql(f"""
      select n,ts_code,B,bucket,y3,a3,tail,y3-a3 as peer,code_board(ts_code) board
      from '{PREV.as_posix()}/scored.parquet'
      where n in (select n from read_csv_auto('{DATES76.as_posix()}/daily.csv'))
    """).df()
    db.close()
    picks = lock(z)
    complete = picks["J"].groupby("n").size().eq(10)
    ok = complete.copy()
    for k,a in picks.items():
        ok &= a.groupby("n")[COL].count().eq(10).all(axis=1).reindex(ok.index)
    d = pd.concat([v.groupby("n")[COL].mean().add_prefix(k+"_") for k,v in picks.items()],axis=1)
    d = d.loc[ok.index[ok]].copy()
    d["common_names"] = picks["J"].groupby("n").shared.sum()
    for i,j in [("H","J"),("H","H2"),("J","H2")]:
        for k in COL:
            d[i+j+"_"+k] = d[i+"_"+k]-d[j+"_"+k]
    d.to_csv(WORK/"daily.csv")
    start = cal.date.searchsorted(pd.Timestamp("2016-01-01"))
    sub = d.rename(index=lambda i:i-start)
    out = dict(initial=z.n.nunique(),constructed=complete.sum(),
               full=profile(d),late=profile(d[d.index.map(cal.year)>=2022]),
               ci={k:circular_ci(sub[k],len(DATES)-start,7701) for k in
                   ["HJ_y3","HJ_a3","HH2_y3","JH2_y3"]},
               leave={str(y):d.loc[d.index.map(cal.year)!=y,"HJ_y3"].mean() for y in range(2016,2024)},
               groups={})
    for k,a in picks.items():
        h = a[a.n.isin(d.index)]
        out["groups"][k] = dict(names=h.ts_code.nunique(),slots=len(h),
                                buckets=h.bucket.value_counts().to_dict(),boards=h.board.value_counts().to_dict())
    for key in ["year","state"]:
        out[key] = {str(k):profile(g) for k,g in d.groupby(d.index.map(cal[key]))}
    (HERE/"r77_results.json").write_text(pd.Series(out).to_json(indent=2,double_precision=12)+"\n",
                                         encoding="utf8",newline="\n")
    print(out["constructed"],out["full"],out["ci"],out["leave"])


if __name__=="__main__":
    run()
