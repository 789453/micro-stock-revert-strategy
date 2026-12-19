"""R60 v2. Test normalized distance of the closing price from the traded price."""
import r57_rolling as base
from r57_rolling import DATES, HERE, SILVER, np, pd, duckdb
from r58_timing import B, phases, predict

WORK = HERE.parent / "scratch/r60"


def extend():
    WORK.mkdir(exist_ok=True,parents=True)
    db = duckdb.connect(config={"threads":10,"memory_limit":"18GB"})
    sessions = pd.DataFrame(dict(n=np.arange(len(DATES)),trade_date=DATES))
    db.register("sessions",sessions)
    db.execute(f"""
        create temp table p as
        select n,ts_code, open/nullif(pre_close,0)-1 g,stock_daily.close/nullif(pre_close,0)-1 ret,
               (high-low)/nullif(pre_close,0) amp, amount, turnover_rate tr,ps_ttm ps,pe_ttm pe,
               amount/nullif(vol*stock_daily.close,0) z0,sell_sm_amount+buy_sm_amount tot
        from '{SILVER}/stock_daily.parquet' join sessions using(trade_date)
        left join '{SILVER}/stock_daily_basic.parquet' using(trade_date,ts_code)
        left join '{SILVER}/stock_moneyflow.parquet' using(trade_date,ts_code)
        where trade_date between '20140101' and '20231231'
    """)
    for year in range(2014,2024):
        first,last = sessions.loc[sessions.trade_date.str.startswith(str(year)),"n"].agg(["min","max"])
        db.execute(f"""
          copy (
            with recent as (
              select n,ts_code, amp,g,
                case when count(z0) over hist=20 then z0/nullif(avg(z0) over hist,0)-1 end x,
                lag(ret,1) over a r1,lag(ret,2) over a r2,
                lag(case when ps>0 then ps/nullif(pe,0) end,3) over a margin,
                case when count(tr) over shock=3 then avg(tr) over shock end tr3,
                case when count(amount) over shock=3 and count(tot) over shock=3
                     then sum(tot) over shock/nullif(sum(amount) over shock,0) end s
              from p where n between {first-22} and {last}
              window hist as (partition by ts_code order by n range between 22 preceding and 3 preceding),
                     shock as (partition by ts_code order by n range between 2 preceding and current row),
                     a as (partition by ts_code order by n)
            )
            select z.*,g,amp,r1,r2,margin,s,x,tr3/nullif(z.turn,0) v
            from '{base.WORK.as_posix()}/{year}.parquet' z join recent using(ts_code,n)
            where g is not null and amp is not null and margin is not null and s is not null
              and x is not null and v is not null order by n,ts_code
          ) to '{WORK.as_posix()}/{year}.parquet' (format parquet)
        """)
    db.close()


def run():
    cal = base.calendar()
    z,opp = base.read_panel(cal,WORK)
    b = [k for k in B if k not in ["e","r"]]+["amp","s"]
    m = b+["e","r","margin"]
    z,folds = predict(z,cal,dict(B=b,M=m,C=m+["x"]),{"C":{"x":1}})
    s,d = base.summarize(z,cal,folds,opp,run="r60",work=WORK,extra=["xx","xv","xs","xmargin"])
    s["phases"] = phases(d)
    s["earnings_delta"] = base.interval((d.M_y3-d.B_y3)[d.common],d.month)
    (HERE/"r60_results.json").write_text(pd.Series(s).to_json(indent=2,double_precision=12),encoding="utf8")
    print(s["counts"],s["intervals"],s["full"]["days"],s["earnings_delta"])
    print({key:s["full"][key]["y3"] for key in [*base.MODELS,"in","out"]})


if __name__=="__main__":
    import sys
    if "--reuse-features" not in sys.argv:
        extend()
    run()

