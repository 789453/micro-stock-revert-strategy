"""R71 v2. Contrast gross financing activity conditional on net contraction."""
from r57_rolling import BOARD_MACRO, DATES, HERE, SILVER, calendar, duckdb, np, pd

WORK = HERE.parent / "scratch/r71"
SCALE = dict(h=.02, L=.05, N=.05, G=.10, past=.10, sigma=.01,
             price=.7, mv=.7, liq=.7, turn=.7, lev=.7)
AUX = ["w", "gap", "y1", "y5"]
MAIN = ["y3", "a3", "tail"]
SHOW = [*MAIN, *AUX, *SCALE, "C", "D", "activity", "d"]


def build():
    db = duckdb.connect(config={"threads": 8, "memory_limit": "18GB"})
    db.execute(BOARD_MACRO)
    sessions = pd.DataFrame(dict(n=np.arange(len(DATES)), trade_date=DATES))
    db.register("sessions", sessions)
    db.execute(f"""
      create temp table b as
        select n,ts_code,circ_mv,turnover_rate,code_board(ts_code) board,
          row_number() over(partition by n order by circ_mv,ts_code)
            /nullif(count(circ_mv) over(partition by n),0) frac
        from '{SILVER}/stock_daily_basic.parquet' join sessions using(trade_date)
        where trade_date between '20140101' and '20231231' and code_board(ts_code) is not null
    """)
    db.execute(f"""
      create temp table p as
        select n,ts_code,close,amount, close/nullif(pre_close,0) g,
            open/nullif(pre_close,0)-1 gap,close/nullif(open,0) y,turnover_rate
        from '{SILVER}/stock_daily.parquet' join sessions using(trade_date)
        left join b using(n,ts_code)
        where trade_date between '20140101' and '20231231' and code_board(ts_code) is not null
    """)
    db.execute(f"""
      create temp table m as
        select n,ts_code,lag(rzye,3) over alltime debt,
          3*avg(rzche) over base c0, 3*avg(rzmre) over base b0,
          sum(rzche) over shock c1,sum(rzmre) over shock b1
        from '{SILVER}/stock_margin_detail.parquet' join sessions using(trade_date)
        where trade_date between '20140101' and '20231231' and code_board(ts_code) is not null
        window alltime as (partition by ts_code order by n),
          base as (partition by ts_code order by n range between 22 preceding and 3 preceding),
          shock as (partition by ts_code order by n range between 2 preceding and current row)
        qualify count(rzche+rzmre) over base=20 and count(rzche+rzmre) over shock=3
    """)
    db.execute(f"""
      copy (
        with path as (
          select n,ts_code,
            case when count(g) over shock=3 then 1-product(g) over shock end d,
            case when count(g) over base=20 then product(g) over base-1 end past,
            stddev_samp(g) over base sigma,lag(close,3) over alltime px,
            case when count(amount) over base=20 then avg(amount) over base end amt,
            case when count(turnover_rate) over base=20 then avg(turnover_rate) over base end tr,
            case when count(amount) over shock=3 then avg(amount) over shock end amt1,
            case when lead(n) over alltime=n+1 then lead(g) over alltime-1 end w,
            case when lead(n,2) over alltime=n+2 then lead(gap,2) over alltime end jump,
            case when lead(n,2) over alltime=n+2 then lead(y,2) over alltime end v,
            case when lead(n,4) over alltime=n+4 then lead(g,3) over alltime end g2,
            case when lead(n,4) over alltime=n+4 then lead(g,4) over alltime end g3,
            case when lead(n,6) over alltime=n+6 then
                      lead(g,5) over alltime*lead(g,6) over alltime end g45
          from p window alltime as (partition by ts_code order by n),
            base as (partition by ts_code order by n range between 22 preceding and 3 preceding),
            shock as (partition by ts_code order by n range between 2 preceding and current row)
        ), grp as (
          select path.*, board,circ_mv,
            case when frac<=.05 then 5 when frac<=.1 then 10 when frac<=.2 then 20
                 when frac<=.5 then 50 else 100 end bucket,
            v*g2*g3-1 y3, v*g2*g3*g45-1 y5
          from path join b on b.n=path.n-3 and b.ts_code=path.ts_code
          where circ_mv is not null
        ), rel as (
          select *, d-(sum(d) over peer-d)/nullif(count(d) over peer-1,0) h,
            y3-(sum(y3) over peer-y3)/nullif(count(y3) over peer-1,0) a3
          from grp window peer as (partition by n,board,bucket)
        ), signal as (
          select n+1 as formation,ts_code,board,bucket,past,sigma,h,d,
            ln(px) price,ln(circ_mv) mv,ln(amt) liq,ln(tr) turn,ln(debt/circ_mv) lev,
            (c1-c0)/debt as repay,(b0-b1)/debt withdrawal,
            (c1-b1)/debt as net,(c0+b0)/debt as base_activity,amt1/amt activity,
            w,jump as gap,v-1 y1,y3,y5,a3,
            case when y3 is not null then (least(v,v*g2,v*g2*g3)<=.95)::int end tail
          from rel join m using(n,ts_code)
          where n+1<{len(DATES)} and d>0 and h>0 and debt>0 and c1>b1
            and px>0 and circ_mv>0 and amt>0 and tr>0 and past is not null
        )
        select formation as n,ts_code,board,bucket,past,sigma,h,d,price,mv,liq,turn,lev,
          repay as C, withdrawal as withdrawal,net as net,base_activity as G,
          repay+withdrawal as L,activity,w,gap,y1,y3,y5,a3,tail
        from signal where repay+withdrawal>0 and repay<>withdrawal order by n,ts_code
      ) to '{WORK.as_posix()}/signal.parquet' (format parquet)
    """)
    db.close()


def pairs(frame):
    # A fixed score metric. IDs within each layer are already sorted by code.
    a = frame[list(SCALE)].to_numpy() / np.array(list(SCALE.values()))
    side = frame.C.to_numpy() > frame.D.to_numpy()
    kept = []
    for ids in frame.groupby(["n", "board", "bucket"], sort=False).indices.values():
        left, right = ids[side[ids]], ids[~side[ids]]
        if not len(left) or not len(right):
            continue
        dist = np.abs(a[left, None]-a[right])
        rms2 = (dist**2).mean(axis=2)
        i, j = np.where((dist.max(axis=2) <= 2) & (dist[:, :, :4].max(axis=2) <= 1) & (rms2 <= 1))
        used = set()
        for k in np.argsort(rms2[i, j], kind="stable"):
            x, z = left[i[k]], right[j[k]]
            if x not in used and z not in used:
                kept.append((x, z))
                used.update([x, z])
    return np.array(kept, dtype=int).reshape(-1, 2)


def circular_ci(day, num, seed, times=4999):
    # Only the date weights of the bootstrap statistic are zero for non-events.
    if not day.notna().any():
        return [np.nan, np.nan]
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, num, size=(times, (num+19)//20))
    idx = ((starts[:, :, None]+np.arange(20)) % num).reshape(times, -1)[:, :num]
    values = day.reindex(range(num)).to_numpy(dtype=float)
    return np.nanquantile(np.nanmean(values[idx], axis=1), [.025, .975]).tolist()


def describe(p):
    days = p.groupby("n")[[s+k for k in SHOW for s in ("X_", "Z_", "delta_")]].mean()
    obs = dict(days=len(days), pairs=len(p), X_names=p.X_ts_code.nunique(), Z_names=p.Z_ts_code.nunique())
    for k in AUX:
        obs[k+"_pairs"] = p["delta_"+k].count()
        obs[k+"_days"] = days["delta_"+k].count()
    return dict(**obs, **days.mean().to_dict())


def study():
    cal = calendar()
    frame = pd.read_parquet(WORK/"signal.parquet").rename(columns={"withdrawal": "D", "net": "N"})
    frame["arm"] = np.where(frame.C>frame.D, "X", "Z")
    frame["year"] = frame.n.map(cal.year)
    opp = frame.groupby(["year", "bucket", "arm"]).agg(
        slots=("n", "size"), days=("n", "nunique"), names=("ts_code", "nunique")).reset_index()
    frame = frame.loc[frame.bucket <= 50].reset_index(drop=True)
    locked = pairs(frame[["n", "board", "bucket", *SCALE, "C", "D"]])
    x, z = (frame.iloc[ids].reset_index(drop=True) for ids in locked.T)
    for k in AUX:
        missing = x[k].isna() | z[k].isna()
        x.loc[missing, k] = np.nan
        z.loc[missing, k] = np.nan
    joined = pd.concat([x[["n", "year", "bucket", "board"]], x.add_prefix("X_"), z.add_prefix("Z_"),
                        (x[SHOW]-z[SHOW]).add_prefix("delta_")], axis=1)
    p = joined.loc[(x[MAIN]-z[MAIN]).notna().all(axis=1)].copy()
    p["state"] = p.n.map(cal.state)
    p.to_parquet(WORK/"pairs.parquet")
    days = p.groupby("n").delta_a3.mean()
    leave = {str(y): days[days.index.map(cal.year) != y].mean() for y in range(2014, 2024)}
    out = dict(opportunities=opp.to_dict("records"), locked=len(locked), locked_days=x.n.nunique(),
               full=describe(p), late=describe(p[p.year>=2022]), leave=leave,
               ci=circular_ci(days, len(DATES), 7101))
    for key in ["year", "state", "board", "bucket"]:
        out[key] = {str(k): describe(g) for k, g in p.groupby(key)}
    (HERE/"r71_results.json").write_text(pd.Series(out).to_json(indent=2, double_precision=12)+"\n",
                                        encoding="utf8", newline="\n")
    for k in ["full", "late"]:
        print(k, {j: round(v, 6) for j,v in out[k].items()
                  if j in ["pairs", "days", "X_a3", "Z_a3", "X_y3", "Z_y3"] or j.startswith("delta_")})
    print(out["ci"], leave)


if __name__ == "__main__":
    import sys
    WORK.mkdir(parents=True, exist_ok=True)
    if "--built" not in sys.argv:
        build()
    study()
