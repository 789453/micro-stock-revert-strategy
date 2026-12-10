"""Frozen R52. Annual formation batches share the 2014–2023 session clock."""
import csv
import json
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path
from statistics import mean

import duckdb

HERE = Path(__file__).resolve().parent
CALENDAR = HERE / "history/2026-12-09/research/r28_calendar.json"
SILVER = Path("D:/Trading/data_ever_26_3_14/data/silver")
BLOCKS = [(2014, 2018), (2019, 2021), (2022, 2023)]
LEVELS = ["solo_y", "sync_y", "solo_a", "sync_a", "solo_l", "sync_l"]
DIFFS = ["delta_y", "delta_a", "delta_l"]
BOARD_MACRO = r"""
CREATE MACRO code_board(code) AS CASE
    WHEN regexp_full_match(code, '(600|601|603|605)[0-9]{3}\.SH') THEN 'sh_main'
    WHEN regexp_full_match(code, '(000|001|002|003|004)[0-9]{3}\.SZ') THEN 'sz_main'
    WHEN regexp_full_match(code, '(300|301)[0-9]{3}\.SZ') THEN 'chinext'
    WHEN regexp_full_match(code, '688[0-9]{3}\.SH') THEN 'star'
    WHEN regexp_full_match(code, '[0-9]{6}\.BJ') THEN 'beijing' END;
"""


def form_batch(db, dates, year):
    indices = [i for i, date in enumerate(dates) if int(date[:4]) == year]
    first, last = indices[0], indices[-1]
    begin, end = max(0, first - 20), min(len(dates) - 1, last + 3)
    db.execute("CREATE TEMP TABLE sessions (n INTEGER, trade_date VARCHAR)")
    db.executemany("INSERT INTO sessions VALUES (?,?)", [(i, dates[i]) for i in range(begin, end + 1)])
    db.execute(BOARD_MACRO)
    db.execute("""
        CREATE TEMP TABLE px AS
        SELECT n, ts_code, open, close, pre_close, close / nullif(pre_close, 0) - 1 AS r
        FROM read_parquet(?) JOIN sessions USING (trade_date)
        WHERE trade_date BETWEEN ? AND ? AND code_board(ts_code) IS NOT NULL
    """, [str(SILVER / "stock_daily.parquet"), dates[begin], dates[end]])
    db.execute("""
        CREATE TEMP TABLE members AS
        WITH ranks AS (
            SELECT n+1 AS n, ts_code, code_board(ts_code) board,
                   row_number() OVER (PARTITION BY n ORDER BY circ_mv, ts_code) /
                   count(*) OVER (PARTITION BY n) AS size_rank
            FROM read_parquet(?) JOIN sessions USING (trade_date)
            WHERE trade_date BETWEEN ? AND ? AND circ_mv IS NOT NULL AND code_board(ts_code) IS NOT NULL
        ), vol AS (
            SELECT n, ts_code, r, CASE WHEN count(r) OVER w = 20 THEN stddev_samp(r) OVER w END AS vol
            FROM px
            WINDOW w AS (PARTITION BY ts_code ORDER BY n RANGE BETWEEN 20 PRECEDING AND 1 PRECEDING)
        )
        SELECT n, ts_code, board, CASE WHEN size_rank <= 0.05 THEN 1 ELSE 2 END AS bucket, r, vol
        FROM ranks JOIN vol USING (n, ts_code)
        WHERE n BETWEEN ? AND ? AND size_rank <= 0.10
    """, [str(SILVER / "stock_daily_basic.parquet"), dates[max(0, first - 1)], dates[last], first, last])
    return db.execute("""
        WITH breadth AS (
            SELECT *, (count(*) FILTER (WHERE r < 0) OVER w - (r < 0)::INT) /
                       nullif(count(r) OVER w - 1, 0) AS b, count(r) OVER w - 1 AS peers
            FROM members WINDOW w AS (PARTITION BY n, board, bucket)
        )
        SELECT n, bucket, ts_code, board, r, vol, b <= 1.0/3 AS solo
        FROM breadth WHERE r <= -0.03 AND peers >= 20 AND vol IS NOT NULL AND (b <= 1.0/3 OR b >= 2.0/3)
        ORDER BY n, bucket, ts_code
    """).fetchall()


def lock_pairs(candidates):
    locks = []
    for (n, _), grouped in groupby(candidates, key=lambda row: row[:2]):
        group = list(grouped)
        available = {row[2]: row for row in group if not row[6]}
        for _, _, code, board, r, vol, solo in group:
            if not solo:
                continue
            eligible = [(abs(r - other[4]) + abs(vol - other[5]), other[2])
                        for other in available.values() if board != other[3]
                        and abs(r - other[4]) <= 0.01 and abs(vol - other[5]) <= 0.01]
            if eligible:
                _, match = min(eligible)
                other = available.pop(match)
                locks.append((n, code, match, board, other[3], r - other[4], vol - other[5]))
    return locks


def label_pairs(db, locks):
    db.execute("""CREATE TEMP TABLE locks (n INT, solo VARCHAR, sync VARCHAR, from_board VARCHAR,
                  to_board VARCHAR, shock_diff DOUBLE, vol_diff DOUBLE)""")
    if not locks:
        return []
    db.executemany("INSERT INTO locks VALUES (?,?,?,?,?,?,?)", locks)
    return db.execute("""
        WITH steps AS (
            SELECT m.*, x.open / nullif(x.pre_close, 0) - 1 AS g,
                   x.close / nullif(x.open, 0) AS p1,
                   y.close / nullif(y.pre_close, 0) AS r2,
                   z.close / nullif(z.pre_close, 0) AS r3
            FROM members m
            LEFT JOIN px x ON x.ts_code=m.ts_code AND x.n=m.n+1
            LEFT JOIN px y ON y.ts_code=m.ts_code AND y.n=m.n+2
            LEFT JOIN px z ON z.ts_code=m.ts_code AND z.n=m.n+3
            WHERE m.n IN (SELECT n FROM locks)
        ), paths AS (
            SELECT *, p1*r2*r3-1 AS y,
                     CASE WHEN p1*r2*r3 IS NOT NULL
                          THEN (least(p1,p1*r2,p1*r2*r3) <= 0.95)::INT END AS l
            FROM steps
        ), labeled AS (
            SELECT *, y - (sum(y) OVER peers - y) / nullif(count(y) OVER peers-1,0) AS a
            FROM paths WINDOW peers AS (PARTITION BY n, board, bucket)
        )
        SELECT d.trade_date, k.from_board, k.to_board, k.shock_diff, k.vol_diff,
               a.y,b.y,a.a,b.a,a.l,b.l,a.g,b.g
        FROM locks k JOIN sessions d ON k.n=d.n
        JOIN labeled a ON a.n=k.n AND a.ts_code=k.solo
        JOIN labeled b ON b.n=k.n AND b.ts_code=k.sync
        ORDER BY d.trade_date,k.solo,k.sync
    """).fetchall()


def day_stats(date, rows):
    rows = list(rows)
    joint = [r for r in rows if all(v is not None for v in r[5:11])]
    gaps = [r for r in rows if all(v is not None for v in r[11:13])]
    item = dict(date=date, locked=len(rows), joint=len(joint), gap_pairs=len(gaps))
    for i, name in enumerate(LEVELS, start=5):
        item[name] = mean(r[i] for r in joint) if joint else None
    for name, i in zip(DIFFS, (5, 7, 9)):
        item[name] = mean(r[i] - r[i+1] for r in joint) if joint else None
    for i, name in [(11, "solo_gap"), (12, "sync_gap")]:
        item[name] = mean(r[i] for r in gaps) if gaps else None
    for i, name in [(3, "shock_diff"), (4, "vol_diff")]:
        item[name] = mean(r[i] for r in rows)
    return item


def summarize(days):
    joint = [d for d in days if d["joint"]]
    record = {
        "locked_days": len(days), "locked_pairs": sum(d["locked"] for d in days),
        "joint_days": len(joint), "joint_pairs": sum(d["joint"] for d in joint),
        "joint_months": len({d["date"][:6] for d in joint}),
        "gap_days": sum(bool(d["gap_pairs"]) for d in days), "gap_pairs": sum(d["gap_pairs"] for d in days),
    }
    record["pairs_without_joint_path"] = record["locked_pairs"] - record["joint_pairs"]
    for name in LEVELS + DIFFS + ["solo_gap", "sync_gap", "shock_diff", "vol_diff"]:
        values = [d[name] for d in days if d[name] is not None]
        record[name] = mean(values) if values else None
    record["five_directions"] = None if not joint else all([
        record["solo_y"] > 0, record["solo_a"] > 0, record["delta_y"] > 0,
        record["delta_a"] > 0, record["delta_l"] <= 0,
    ])
    return record


def main():
    calendar = json.loads(CALENDAR.read_text(encoding="utf-8"))
    dates = [d for d in calendar["sse_notice_dates"] if "20140101" <= d <= "20231231"]
    observations = []
    for year in range(2014, 2024):
        with duckdb.connect(config={"threads": 4, "memory_limit": "5GB"}) as db:
            candidates = form_batch(db, dates, year)
            observations.extend(label_pairs(db, lock_pairs(candidates)))
        print(f"{year} formed and labeled", flush=True)
    days = [day_stats(date, rows) for date, rows in groupby(observations, key=lambda r: r[0])]
    overall = summarize(days)
    blocks = {f"{start}-{end}": summarize([d for d in days if start <= int(d["date"][:4]) <= end])
              for start, end in BLOCKS}
    joint = [d for d in days if d["joint"]]
    months = sorted({d["date"][:6] for d in joint})
    ranges = {}
    for name in DIFFS:
        values = [mean(d[name] for d in joint if d["date"][:6] != month) for month in months] if len(months)>1 else []
        ranges[name] = [min(values), max(values)] if values else None
    sufficient = all(b["joint_days"] >= 24 and b["joint_months"] >= 12 for b in blocks.values())
    status = ("insufficient_identification" if not sufficient else
              "eligible_for_attribution" if overall["five_directions"] and blocks["2022-2023"]["five_directions"]
              else "rejected")
    result = {"overall": overall, "blocks": blocks, "leave_one_month_out_range": ranges,
              "locked_board_directions": dict(sorted(Counter(f"{r[1]}->{r[2]}" for r in observations).items())),
              "joint_board_directions": dict(sorted(Counter(f"{r[1]}->{r[2]}" for r in observations
                                                            if all(v is not None for v in r[5:11])).items())),
              "status": status}
    (HERE / "r52_results.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    with (HERE / "r52_pair_days.csv").open("w", encoding="utf-8", newline="") as out:
        fields = ["date", "locked", "joint", "gap_pairs", *LEVELS, *DIFFS, "solo_gap", "sync_gap", "shock_diff", "vol_diff"]
        writer = csv.DictWriter(out, fieldnames=fields)
        writer.writeheader()
        writer.writerows(joint)


if __name__ == "__main__":
    main()
