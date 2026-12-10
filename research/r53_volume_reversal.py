"""R53 v2: locked high/ordinary-volume pairs, 2014–2023 only."""

import argparse
import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from itertools import groupby
from math import log, sqrt
from pathlib import Path
from statistics import mean

import duckdb


HERE = Path(__file__).resolve().parent
CALENDAR = HERE.parent / "archive/a-share/research/history/2026-12-09/research/r28_calendar.json"
SILVER = Path("D:/Trading/data_ever_26_3_14/data/silver")
BLOCKS = [(2014, 2018), (2019, 2021), (2022, 2023)]
LABELS = {"y": 3, "a": 3, "l": 3, "gap": 1, "y1": 1, "y5": 5}
FEATURES = ("drawdown", "trend", "volatility", "log_amount", "last_return")
LIMITS = (0.01, 0.05, 0.01, log(2), 0.01)
COUNTS = ("high_candidates", "ordinary_candidates", "locked", "joint", "main_undefined",
          "main_not_mature", "gap_pairs", "y1_pairs", "y5_pairs")

# R52 board mapping, fixed in the R53 card.
BOARD_MACRO = r"""
CREATE MACRO code_board(code) AS CASE
    WHEN regexp_full_match(code, '(600|601|603|605)[0-9]{3}\.SH') THEN 'sh_main'
    WHEN regexp_full_match(code, '(000|001|002|003|004)[0-9]{3}\.SZ') THEN 'sz_main'
    WHEN regexp_full_match(code, '(300|301)[0-9]{3}\.SZ') THEN 'chinext'
    WHEN regexp_full_match(code, '688[0-9]{3}\.SH') THEN 'star'
    WHEN regexp_full_match(code, '[0-9]{6}\.BJ') THEN 'beijing' END;
"""


@dataclass(frozen=True)
class Candidate:
    code: str
    high_volume: bool
    features: tuple[float, ...]


def prepare_batch(db, dates, silver, first, last):
    begin = max(0, first - 22)
    end = min(len(dates) - 1, last + 5)
    db.execute("CREATE TEMP TABLE sessions (n INTEGER, trade_date VARCHAR)")
    db.executemany("INSERT INTO sessions VALUES (?, ?)", [(i, dates[i]) for i in range(begin, end + 1)])
    db.execute(BOARD_MACRO)
    db.execute("""
        CREATE TEMP TABLE px AS
        SELECT n, ts_code, open, close, pre_close, amount, close / NULLIF(pre_close, 0) - 1 AS r
        FROM read_parquet(?) JOIN sessions USING (trade_date)
        WHERE trade_date BETWEEN ? AND ? AND code_board(ts_code) IS NOT NULL
    """, [str(silver / "stock_daily.parquet"), dates[begin], dates[end]])
    db.execute("""
        CREATE TEMP TABLE ranks AS
        SELECT n, ts_code, row_number() OVER (PARTITION BY n ORDER BY circ_mv, ts_code) /
               count(*) OVER (PARTITION BY n) AS rank_frac
        FROM read_parquet(?) JOIN sessions USING (trade_date)
        WHERE trade_date BETWEEN ? AND ? AND circ_mv IS NOT NULL AND code_board(ts_code) IS NOT NULL
    """, [str(silver / "stock_daily_basic.parquet"), dates[max(0, first - 3)], dates[last - 1]])
    db.execute("""
        CREATE TEMP TABLE members AS
        SELECT p.n, p.ts_code, code_board(p.ts_code) AS board,
               CASE WHEN earlier.rank_frac <= 0.05 THEN 1 WHEN earlier.rank_frac <= 0.10 THEN 2
                    WHEN earlier.rank_frac <= 0.20 THEN 3 WHEN earlier.rank_frac <= 0.50 THEN 4
                    ELSE 5 END AS bucket,
               recent.rank_frac <= 0.10 AS main_pool
        FROM px p JOIN ranks earlier ON earlier.ts_code = p.ts_code AND earlier.n = p.n - 3
        LEFT JOIN ranks recent ON recent.ts_code = p.ts_code AND recent.n = p.n - 1
        WHERE p.n BETWEEN ? AND ?
    """, [first, last])


def form_candidates(db):
    return db.execute("""
        WITH features AS (
            SELECT n, ts_code, r,
                   CASE WHEN count(r) OVER shock = 3 THEN product(1 + r) OVER shock - 1 END AS d,
                   CASE WHEN count(r) OVER prior = 20 THEN product(1 + r) OVER prior - 1 END AS m,
                   CASE WHEN count(r) OVER prior = 20 THEN stddev_samp(r) OVER prior END AS s,
                   CASE WHEN count(amount) OVER prior = 20 THEN avg(amount) OVER prior END AS q,
                   CASE WHEN count(amount) OVER shock = 3 THEN avg(amount) OVER shock END AS shock_amount
            FROM px
            WINDOW shock AS (PARTITION BY ts_code ORDER BY n RANGE BETWEEN 2 PRECEDING AND CURRENT ROW),
                   prior AS (PARTITION BY ts_code ORDER BY n RANGE BETWEEN 22 PRECEDING AND 3 PRECEDING)
        ), eligible AS (
            SELECT f.n, m.board, m.bucket, f.ts_code, f.d, f.m, f.s, f.r,
                   ln(CASE WHEN f.q > 0 THEN f.q END) AS log_q,
                   f.shock_amount / NULLIF(f.q, 0) AS v
            FROM features f JOIN members m USING (n, ts_code)
            WHERE m.main_pool AND f.d < 0 AND f.m IS NOT NULL AND f.s IS NOT NULL AND f.q > 0
        )
        SELECT n, board, bucket, ts_code, v >= 1.5 AS high_volume, d, m, s, log_q, r
        FROM eligible
        WHERE v >= 1.5 OR v BETWEEN 0.8 AND 1.2
        ORDER BY n, board, bucket, ts_code
    """).fetchall()


def lock_pairs(rows, days):
    locks = []
    for (n, _, _), group in groupby(rows, key=lambda row: row[:3]):
        candidates = [Candidate(code, high_volume, tuple(features)) for _, _, _, code, high_volume, *features in group]
        high = [candidate for candidate in candidates if candidate.high_volume]
        available = {candidate.code: candidate for candidate in candidates if not candidate.high_volume}
        days[n]["high_candidates"] += len(high)
        days[n]["ordinary_candidates"] += len(available)
        for treated in high:
            best = None
            best_deltas = None
            for control in available.values():
                deltas = tuple(t - c for t, c in zip(treated.features, control.features))
                if any(abs(delta) > limit for delta, limit in zip(deltas, LIMITS)):
                    continue
                key = (sum(abs(delta) / limit for delta, limit in zip(deltas, LIMITS)), control.code)
                if best is None or key < best:
                    best, best_deltas = key, deltas
            if best is not None:
                control = available.pop(best[1])
                locks.append((n, treated.code, control.code, *best_deltas))
    return locks


def label_pairs(db, locks):
    if not locks:
        return []
    db.execute("""
        CREATE TEMP TABLE locks (n INTEGER, high_code VARCHAR, ordinary_code VARCHAR,
            drawdown DOUBLE, trend DOUBLE, volatility DOUBLE, log_amount DOUBLE, last_return DOUBLE)
    """)
    db.executemany("INSERT INTO locks VALUES (?, ?, ?, ?, ?, ?, ?, ?)", locks)
    return db.execute("""
        WITH steps AS (
            SELECT m.n, m.ts_code, m.board, m.bucket, p1.open / NULLIF(p1.pre_close, 0) - 1 AS gap,
                   p1.close / NULLIF(p1.open, 0) AS p1,
                   1 + p2.r AS r2, 1 + p3.r AS r3, 1 + p4.r AS r4, 1 + p5.r AS r5
            FROM members m
            LEFT JOIN px p1 ON p1.ts_code = m.ts_code AND p1.n = m.n + 1
            LEFT JOIN px p2 ON p2.ts_code = m.ts_code AND p2.n = m.n + 2
            LEFT JOIN px p3 ON p3.ts_code = m.ts_code AND p3.n = m.n + 3
            LEFT JOIN px p4 ON p4.ts_code = m.ts_code AND p4.n = m.n + 4
            LEFT JOIN px p5 ON p5.ts_code = m.ts_code AND p5.n = m.n + 5
        ), paths AS (
            SELECT *, p1 * r2 AS p2, p1 * r2 * r3 AS p3 FROM steps
        ), levels AS (
            SELECT n, ts_code, board, bucket, gap, p1 - 1 AS y1, p3 - 1 AS y,
                   p3 * r4 * r5 - 1 AS y5,
                   CASE WHEN p3 IS NOT NULL THEN (least(p1, p2, p3) <= 0.95)::INTEGER END AS l
            FROM paths
        ), labels AS (
            SELECT *, y - (sum(y) OVER peers - y) / NULLIF(count(y) OVER peers - 1, 0) AS a
            FROM levels WINDOW peers AS (PARTITION BY n, board, bucket)
        )
        SELECT k.n, k.drawdown, k.trend, k.volatility, k.log_amount, k.last_return,
               h.y, c.y, h.a, c.a, h.l, c.l, h.gap, c.gap, h.y1, c.y1, h.y5, c.y5
        FROM locks k JOIN labels h ON h.n = k.n AND h.ts_code = k.high_code
        JOIN labels c ON c.n = k.n AND c.ts_code = k.ordinary_code
        ORDER BY k.n, k.high_code
    """).fetchall()


def add_labels(days, rows):
    for n, grouped in groupby(rows, key=lambda row: row[0]):
        day = days[n]
        pairs = [row[1:] for row in grouped]
        main = [pair for pair in pairs if all(value is not None for value in pair[5:11])]
        day["locked"] = len(pairs)
        day["joint"] = len(main)
        missing = "main_not_mature" if n + LABELS["y"] >= len(days) else "main_undefined"
        day[missing] = len(pairs) - len(main)

        for i, name in enumerate(FEATURES):
            day[f"match_{name}"] = mean(pair[i] for pair in pairs)

        for i, name in enumerate(LABELS, start=0):
            high, ordinary = 5 + 2 * i, 6 + 2 * i
            if name in ("y", "a", "l"):
                eligible = main
            else:
                eligible = [pair for pair in pairs if pair[high] is not None and pair[ordinary] is not None]
                day[f"{name}_pairs"] = len(eligible)
            if eligible:
                day[f"high_{name}"] = mean(pair[high] for pair in eligible)
                day[f"ordinary_{name}"] = mean(pair[ordinary] for pair in eligible)
                day[f"delta_{name}"] = mean(pair[high] - pair[ordinary] for pair in eligible)


def average_present(days, field):
    values = [day[field] for day in days if field in day]
    return mean(values) if values else None


def summarize(days):
    totals = {field: sum(day[field] for day in days) for field in COUNTS}
    totals["sessions"] = len(days)
    for field in ("locked", "joint", "gap_pairs", "y1_pairs", "y5_pairs"):
        totals[f"{field}_days"] = sum(day[field] > 0 for day in days)
    totals["locked_day_share"] = totals["locked_days"] / len(days)
    totals["joint_day_share"] = totals["joint_days"] / len(days)
    totals["joint_months"] = len({day["date"][:6] for day in days if day["joint"]})
    totals["levels"] = {f"{leg}_{name}": average_present(days, f"{leg}_{name}")
                        for name in LABELS for leg in ("high", "ordinary", "delta")}
    totals["match_balance_locked_day_weighted"] = {
        name: average_present(days, f"match_{name}") for name in FEATURES
    }
    return totals


def monthly_inference(days):
    joint = [day for day in days if day["joint"]]
    sums = defaultdict(float)
    centered = defaultdict(float)
    point = average_present(joint, "delta_y")
    for day in joint:
        month = day["date"][:6]
        sums[month] += day["delta_y"]
        centered[12 * int(month[:4]) + int(month[4:])] += day["delta_y"] - point
    if len(sums) < 2:
        return {"se": None, "ci95": None, "excluded_month": None, "without_month": None}

    lag_one = sum(u * centered.get(month - 1, 0) for month, u in centered.items())
    variance = len(centered) / (len(centered) - 1) * (sum(u * u for u in centered.values()) + lag_one)
    se = sqrt(variance) / len(joint) if variance >= 0 else None
    largest = min(sums, key=lambda month: (-sums[month], month))
    remaining = [day for day in joint if day["date"][:6] != largest]
    return {"se": se, "ci95": [point - 1.96 * se, point + 1.96 * se] if se is not None else None,
            "excluded_month": largest, "without_month": average_present(remaining, "delta_y")}


def decide(overall, blocks, inference):
    levels = overall["levels"]
    late = blocks["2022-2023"]["levels"]
    comparisons = {
        "high_y_above_30bp": levels["high_y"] is not None and levels["high_y"] > 0.003,
        "high_a_above_zero": levels["high_a"] is not None and levels["high_a"] > 0,
        "delta_l_nonpositive": levels["delta_l"] is not None and levels["delta_l"] <= 0,
        "late_delta_y_positive": late["delta_y"] is not None and late["delta_y"] > 0,
        "late_delta_l_nonpositive": late["delta_l"] is not None and late["delta_l"] <= 0,
    }
    enough = all(block["joint_days"] >= 60 and block["joint_months"] >= 12 for block in blocks.values())
    ci = inference["ci95"]
    if not enough or ci is None:
        status = "insufficient_identification"
    elif ci[1] <= 0.001:
        status = "economic_increment_insufficient"
    elif ci[0] <= 0.001:
        status = "insufficient_identification"
    elif not all(comparisons.values()):
        status = "point_estimate_gates_failed"
    else:
        status = "eligible_for_further_attribution"
    return {"status": status, "sufficient_joint_days_and_months": enough, "point_gates": comparisons}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--silver", type=Path, default=SILVER)
    parser.add_argument("--days-out", type=Path, default=HERE.parent / "scratch/r53_pair_days.csv")
    parser.add_argument("--summary-out", type=Path, default=HERE / "r53_results.json")
    args = parser.parse_args()

    dates = [date for date in json.loads(CALENDAR.read_text(encoding="utf-8"))["sse_notice_dates"]
             if "20140101" <= date <= "20231231"]
    days = [dict.fromkeys(COUNTS, 0) | {"date": date} for date in dates]
    for year, group in groupby(range(len(dates)), key=lambda pos: dates[pos][:4]):
        indices = list(group)
        with duckdb.connect(config={"threads": 4, "memory_limit": "5GB"}) as db:
            prepare_batch(db, dates, args.silver, indices[0], indices[-1])
            locks = lock_pairs(form_candidates(db), days)
            add_labels(days, label_pairs(db, locks))
        print(f"{year} formed and labeled", flush=True)

    overall = summarize(days)
    blocks = {f"{start}-{end}": summarize([day for day in days if start <= int(day["date"][:4]) <= end])
              for start, end in BLOCKS}
    inference = monthly_inference(days)
    summary = {"version": "R53 v2", "overall": overall, "blocks": blocks, "monthly_inference": inference,
               "decision": decide(overall, blocks, inference)}

    args.days_out.parent.mkdir(parents=True, exist_ok=True)
    fields = ["date", *COUNTS, *(f"match_{name}" for name in FEATURES), *overall["levels"]]
    with args.days_out.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=fields)
        writer.writeheader()
        writer.writerows(days)

    args.summary_out.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
