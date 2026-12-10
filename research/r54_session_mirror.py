"""R54 v2: four-leg opening/intraday mirrors, within 2014–2023."""

import argparse
import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from itertools import groupby
from math import log
from pathlib import Path
from statistics import mean

import duckdb

from r53_volume_reversal import BLOCKS, BOARD_MACRO, CALENDAR, SILVER, average_present, monthly_inference


HERE = Path(__file__).resolve().parent
LEGS = ("DI", "DG", "UI", "UG")
BASE_FIELDS = ("shock_size", "trend", "volatility", "log_amount", "opening_share")
BASE_LIMITS = (0.005, 0.05, 0.01, log(2), 0.15)
MIRROR_LIMIT = 0.003
LABELS = ("y", "a", "l", "gap", "y1", "y5")
COUNT_FIELDS = tuple(f"candidates_{leg}" for leg in LEGS) + (
    "locked", "joint", "undefined", "not_mature", "gap_groups", "y1_groups", "y5_groups", "cross_clock_groups"
)
METRIC_FIELDS = (
    *(f"{label}_{leg}" for label in (*LABELS, "cross_gap", "cross_y") for leg in LEGS),
    *(f"{label}_{contrast}" for label in ("y", "gap", "y1", "y5", "cross_gap", "cross_y")
      for contrast in ("N", "P", "E")),
    "y_D_mirror", "y_E_bound", "delta_l",
    *(f"mirror_{pair}_{component}" for pair in ("DI_UI", "DG_UG") for component in ("g", "i")),
    *(f"balance_{leg}_{field}" for leg in LEGS[1:] for field in BASE_FIELDS),
)


@dataclass(frozen=True)
class Candidate:
    code: str
    g: float
    i: float
    risk: tuple[float, ...]


def prepare_batch(db, dates, silver, first, last):
    begin, end = max(0, first - 20), min(len(dates) - 1, last + 5)
    db.execute("CREATE TEMP TABLE sessions (n INTEGER, trade_date VARCHAR)")
    db.executemany("INSERT INTO sessions VALUES (?, ?)", [(n, dates[n]) for n in range(begin, end + 1)])
    db.execute(BOARD_MACRO)
    db.execute("""
        CREATE TEMP TABLE px AS
        SELECT n, ts_code, open, close, pre_close, amount,
               close / NULLIF(pre_close, 0) AS close_ratio,
               ln(CASE WHEN open > 0 AND pre_close > 0 THEN open / pre_close END) AS g,
               ln(CASE WHEN close > 0 AND open > 0 THEN close / open END) AS i
        FROM read_parquet(?) JOIN sessions USING (trade_date)
        WHERE trade_date BETWEEN ? AND ? AND code_board(ts_code) IS NOT NULL
    """, [str(silver / "stock_daily.parquet"), dates[begin], dates[end]])
    db.execute("""
        CREATE TEMP TABLE members AS
        WITH ranks AS (
            SELECT n, ts_code, row_number() OVER (PARTITION BY n ORDER BY circ_mv, ts_code) /
                   count(*) OVER (PARTITION BY n) AS rank_frac
            FROM read_parquet(?) JOIN sessions USING (trade_date)
            WHERE trade_date BETWEEN ? AND ? AND circ_mv IS NOT NULL AND code_board(ts_code) IS NOT NULL
        )
        SELECT p.n, p.ts_code, code_board(p.ts_code) AS board,
               CASE WHEN r.rank_frac <= 0.05 THEN 1 ELSE 2 END AS bucket
        FROM px p JOIN ranks r ON r.ts_code = p.ts_code AND r.n = p.n - 1
        WHERE p.n BETWEEN ? AND ? AND r.rank_frac <= 0.10
    """, [str(silver / "stock_daily_basic.parquet"), dates[max(0, first - 1)], dates[last - 1], first, last])


def form_candidates(db):
    return db.execute("""
        WITH features AS (
            SELECT n, ts_code, g, i, g + i AS d,
                   CASE WHEN count(g + i) OVER w = 20 THEN sum(g + i) OVER w END AS m,
                   CASE WHEN count(g + i) OVER w = 20 THEN stddev_samp(g + i) OVER w END AS s,
                   CASE WHEN count(amount) OVER w = 20 THEN avg(amount) OVER w END AS q,
                   CASE WHEN count(g + i) OVER w = 20 THEN sum(abs(g)) OVER w /
                       NULLIF((sum(abs(g)) OVER w + sum(abs(i)) OVER w), 0) END AS b
            FROM px
            WINDOW w AS (PARTITION BY ts_code ORDER BY n RANGE BETWEEN 20 PRECEDING AND 1 PRECEDING)
        ), classified AS (
            SELECT f.n, m.board, m.bucket, f.ts_code, g, i, abs(d) AS shock_size,
                   f.m, s, ln(CASE WHEN q > 0 THEN q END) AS log_q, b,
                   CASE WHEN abs(i / d) >= 0.75 THEN (CASE WHEN d < 0 THEN 'DI' ELSE 'UI' END)
                        WHEN abs(i / d) <= 0.25 THEN (CASE WHEN d < 0 THEN 'DG' ELSE 'UG' END)
                   END AS leg
            FROM features f JOIN members m USING (n, ts_code)
            WHERE abs(d) >= 0.02 AND g * d >= 0 AND i * d >= 0
              AND f.m IS NOT NULL AND s IS NOT NULL AND q > 0 AND b IS NOT NULL
        )
        SELECT n, board, bucket, ts_code, leg, g, i, shock_size, m, s, log_q, b
        FROM classified WHERE leg IS NOT NULL
        ORDER BY n, board, bucket, ts_code
    """).fetchall()


def baseline_distance(anchor, candidate):
    deltas = tuple((value - base) / limit for value, base, limit in zip(candidate.risk, anchor.risk, BASE_LIMITS))
    return sum(map(abs, deltas)) if all(abs(delta) <= 1 for delta in deltas) else None


def mirror_differences(down, up):
    return (abs(abs(down.g) - abs(up.g)), abs(abs(down.i) - abs(up.i)))


def nearest_mirror(down, eligible):
    choices = []
    for baseline, candidate in eligible:
        gaps = mirror_differences(down, candidate)
        if max(gaps) <= MIRROR_LIMIT:
            choices.append((baseline + sum(gaps) / MIRROR_LIMIT, candidate.code, candidate))
    return min(choices, default=(None, None, None))[2]


def lock_groups(rows, days):
    locks = []
    for (n, _, _), grouped in groupby(rows, key=lambda row: row[:3]):
        by_leg = {leg: {} for leg in LEGS}
        for _, _, _, code, leg, g, i, *risk in grouped:
            by_leg[leg][code] = Candidate(code, g, i, tuple(risk))
            days[n][f"candidates_{leg}"] += 1

        for di in by_leg["DI"].values():
            eligible = {}
            for leg in LEGS[1:]:
                eligible[leg] = []
                for candidate in by_leg[leg].values():
                    distance = baseline_distance(di, candidate)
                    if distance is not None:
                        eligible[leg].append((distance, candidate))
            ui = nearest_mirror(di, eligible["UI"])
            if ui is None:
                continue
            for _, dg in sorted(eligible["DG"], key=lambda item: (item[0], item[1].code)):
                ug = nearest_mirror(dg, eligible["UG"])
                if ug is not None:
                    locks.append((n, (di, dg, ui, ug)))
                    for leg, chosen in zip(LEGS[1:], (dg, ui, ug)):
                        del by_leg[leg][chosen.code]
                    break
    return locks


def label_groups(db, locks):
    if not locks:
        return []
    db.execute("CREATE TEMP TABLE locked_legs (group_id INTEGER, leg_id INTEGER, n INTEGER, ts_code VARCHAR)")
    db.executemany("INSERT INTO locked_legs VALUES (?, ?, ?, ?)", [
        (group_id, leg_id, n, member.code)
        for group_id, (n, members) in enumerate(locks)
        for leg_id, member in enumerate(members)
    ])
    return db.execute("""
        WITH steps AS (
            SELECT m.*, p1.open / NULLIF(p1.pre_close, 0) - 1 AS gap,
                   p1.close / NULLIF(p1.open, 0) AS p1,
                   p2.close_ratio AS r2, p3.close_ratio AS r3, p4.close_ratio AS r4, p5.close_ratio AS r5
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
        SELECT k.group_id, t.y, t.a, t.l, t.gap, t.y1, t.y5
        FROM locked_legs k JOIN labels t USING (n, ts_code)
        ORDER BY k.group_id, k.leg_id
    """).fetchall()


def point_contrasts(values):
    di, dg, ui, ug = values
    n, p = di - dg, ug - ui
    return n, p, n - p


def record_levels(stats, prefix, values):
    for leg, result in zip(LEGS, values):
        stats[f"{prefix}_{leg}"].append(result)


def record_contrasts(stats, prefix, values):
    for name, value in zip(("N", "P", "E"), point_contrasts(values)):
        stats[f"{prefix}_{name}"].append(value)


def add_observations(days, locks, label_rows):
    daily_metrics = defaultdict(lambda: defaultdict(list))
    for group_id, rows in groupby(label_rows, key=lambda row: row[0]):
        n, members = locks[group_id]
        day = days[n]
        stats = daily_metrics[n]
        day["locked"] += 1
        differences = mirror_differences(members[0], members[2]) + mirror_differences(members[1], members[3])
        penalty = sum(differences)
        for name, mismatch in zip(("DI_UI_g", "DI_UI_i", "DG_UG_g", "DG_UG_i"), differences):
            stats[f"mirror_{name}"].append(mismatch)
        for leg, member in zip(LEGS[1:], members[1:]):
            for field, actual, base in zip(BASE_FIELDS, member.risk, members[0].risk):
                stats[f"balance_{leg}_{field}"].append(actual - base)

        columns = dict(zip(LABELS, zip(*(row[1:] for row in rows))))
        for prefix in ("gap", "y1", "y5"):
            values = columns[prefix]
            if all(value is not None for value in values):
                day[f"{prefix}_groups"] += 1
                record_levels(stats, prefix, values)
                record_contrasts(stats, prefix, values)

        if not all(value is not None for name in ("y", "a", "l") for value in columns[name]):
            day["not_mature" if n + 3 >= len(days) else "undefined"] += 1
            continue

        day["joint"] += 1
        for prefix in ("y", "a", "l"):
            record_levels(stats, prefix, columns[prefix])
        record_contrasts(stats, "y", columns["y"])
        stats["y_D_mirror"].append(penalty)
        stats["y_E_bound"].append(point_contrasts(columns["y"])[2] - penalty)
        stats["delta_l"].append(columns["l"][0] - columns["l"][1])

        if all(value is not None for value in columns["gap"]):
            day["cross_clock_groups"] += 1
            for prefix in ("gap", "y"):
                record_levels(stats, f"cross_{prefix}", columns[prefix])
                record_contrasts(stats, f"cross_{prefix}", columns[prefix])

    for n, stats in daily_metrics.items():
        days[n].update({key: mean(values) for key, values in stats.items()})


def summarize(days):
    summary = {field: sum(day[field] for day in days) for field in COUNT_FIELDS}
    summary["sessions"] = len(days)
    for field in ("locked", "joint", "gap_groups", "y1_groups", "y5_groups", "cross_clock_groups"):
        summary[f"{field}_days"] = sum(day[field] > 0 for day in days)
    summary["locked_day_share"] = summary["locked_days"] / len(days)
    summary["joint_day_share"] = summary["joint_days"] / len(days)
    summary["joint_months"] = len({day["date"][:6] for day in days if day["joint"]})
    summary["levels"] = {key: average_present(days, key) for key in METRIC_FIELDS}
    return summary


def decide(overall, blocks, inference):
    levels, late = overall["levels"], blocks["2022-2023"]["levels"]
    gates = {
        "di_y_above_30bp": levels.get("y_DI") is not None and levels["y_DI"] > 0.003,
        "di_a_above_zero": levels.get("a_DI") is not None and levels["a_DI"] > 0,
        "delta_l_nonpositive": levels.get("delta_l") is not None and levels["delta_l"] <= 0,
        "late_n_positive": late.get("y_N") is not None and late["y_N"] > 0,
        "late_e_bound_positive": late.get("y_E_bound") is not None and late["y_E_bound"] > 0,
        "late_delta_l_nonpositive": late.get("delta_l") is not None and late["delta_l"] <= 0,
    }
    enough = all(part["joint_days"] >= 60 and part["joint_months"] >= 12 for part in blocks.values())
    intervals = [stat["ci95"] for stat in inference.values()]
    point_gates_reached = False
    if not enough:
        status = "insufficient_identification"
    elif any(interval is not None and interval[1] <= 0.001 for interval in intervals):
        status = "economic_increment_insufficient"
    elif any(interval is None or interval[0] <= 0.001 for interval in intervals):
        status = "insufficient_identification"
    else:
        point_gates_reached = True
        status = "eligible_for_further_attribution" if all(gates.values()) else "point_estimate_gates_failed"
    return {"status": status, "sufficient_joint_days_and_months": enough,
            "point_gates": gates if point_gates_reached else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--silver", type=Path, default=SILVER)
    parser.add_argument("--days-out", type=Path, default=HERE.parent / "scratch/r54_mirror_days.csv")
    parser.add_argument("--summary-out", type=Path, default=HERE / "r54_results.json")
    args = parser.parse_args()

    dates = [date for date in json.loads(CALENDAR.read_text(encoding="utf-8"))["sse_notice_dates"]
             if "20140101" <= date <= "20231231"]
    days = [dict.fromkeys(COUNT_FIELDS, 0) | {"date": date} for date in dates]
    for year, group in groupby(range(len(dates)), key=lambda n: dates[n][:4]):
        indices = list(group)
        with duckdb.connect(config={"threads": 4, "memory_limit": "5GB"}) as db:
            prepare_batch(db, dates, args.silver, indices[0], indices[-1])
            locks = lock_groups(form_candidates(db), days)
            add_observations(days, locks, label_groups(db, locks))
        print(f"{year} formed and labeled", flush=True)

    overall = summarize(days)
    blocks = {f"{start}-{end}": summarize([day for day in days if start <= int(day["date"][:4]) <= end])
              for start, end in BLOCKS}
    inference = {key: monthly_inference([dict(day, delta_y=day[key]) for day in days if day["joint"]])
                 for key in ("y_N", "y_E_bound")}
    result = {"version": "R54 v2", "overall": overall, "blocks": blocks, "monthly_inference": inference,
              "decision": decide(overall, blocks, inference)}

    args.days_out.parent.mkdir(parents=True, exist_ok=True)
    with args.days_out.open("w", encoding="utf-8", newline="") as out:
        table = csv.DictWriter(out, fieldnames=["date", *COUNT_FIELDS, *METRIC_FIELDS])
        table.writeheader()
        table.writerows(days)
    args.summary_out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
