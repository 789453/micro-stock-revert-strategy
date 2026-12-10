"""R56 v2: same-pair decisions using linked and risk-matched peers."""

import argparse
import csv
import json
from itertools import groupby
from math import log
from pathlib import Path
from statistics import mean

import duckdb
import numpy as np

from r53_volume_reversal import BLOCKS, BOARD_MACRO, CALENDAR, SILVER, average_present, monthly_inference


HERE = Path(__file__).resolve().parent
LIMITS = np.array([0.10, 0.01, log(2), log(2)])
PEER_COUNT = 10
COUNT_FIELDS = ("candidates", "locked", "locked_disagreement", "joint", "joint_disagreement",
                "undefined", "not_mature", "gap_pairs", "y1_pairs", "y5_pairs", "cross_pairs")
LEVEL_FIELDS = ("y", "l", "a_c", "a_r", "p_c1", "p_c2", "p_c3", "p_r1", "p_r2", "p_r3")
METRIC_FIELDS = (
    "delta_y", "delta_l", "peer_overlap", "linked_min_correlation", "risk_min_correlation",
    "gap_delta", "y1_delta", "y5_delta", "cross_gap_delta", "cross_y_delta",
    *(f"{subset}{rule}_{label}" for subset in ("", "discordant_")
      for rule in ("link", "risk") for label in LEVEL_FIELDS),
)


def read_batch(db, dates, silver, first, last):
    begin, end = max(0, first - 60), min(len(dates) - 1, last + 5)
    db.execute("CREATE TEMP TABLE sessions(n INTEGER, trade_date VARCHAR)")
    db.executemany("INSERT INTO sessions VALUES (?, ?)", [(n, dates[n]) for n in range(begin, end + 1)])
    db.execute(BOARD_MACRO)
    db.execute("""
        CREATE TEMP TABLE px AS
        SELECT n, ts_code, open, close, pre_close, amount, close / NULLIF(pre_close, 0) AS ratio
        FROM read_parquet(?) JOIN sessions USING (trade_date)
        WHERE trade_date BETWEEN ? AND ? AND code_board(ts_code) IS NOT NULL
    """, [str(silver / "stock_daily.parquet"), dates[begin], dates[end]])
    return db.execute("""
        WITH ranks AS (
            SELECT n, ts_code, row_number() OVER (PARTITION BY n ORDER BY circ_mv, ts_code) /
                   count(*) OVER (PARTITION BY n) AS fraction
            FROM read_parquet(?) JOIN sessions USING (trade_date)
            WHERE trade_date BETWEEN ? AND ? AND circ_mv IS NOT NULL AND code_board(ts_code) IS NOT NULL
        ), history AS (
            SELECT n, ts_code, close, count(ratio) OVER w AS observed, count(amount) OVER w AS amount_count,
                   list(ratio - 1 ORDER BY n) OVER w AS returns, product(ratio) OVER w - 1 AS trend,
                   stddev_samp(ratio - 1) OVER w AS volatility, avg(amount) OVER w AS q
            FROM px
            WINDOW w AS (PARTITION BY ts_code ORDER BY n RANGE BETWEEN 59 PRECEDING AND CURRENT ROW)
        ), profiles AS (
            SELECT h.n + 1 AS n, h.ts_code, code_board(h.ts_code) AS board,
                   CASE WHEN fraction <= 0.05 THEN 1 ELSE 2 END AS bucket,
                   trend, volatility, ln(CASE WHEN q > 0 THEN q END) AS log_amount,
                   ln(CASE WHEN close > 0 THEN close END) AS log_price, returns
            FROM history h JOIN ranks USING (n, ts_code)
            WHERE fraction <= 0.10 AND observed = 60 AND amount_count = 60 AND q > 0 AND close > 0
              AND h.n + 1 BETWEEN ? AND ?
        ), first_leg AS (
            SELECT m.*, t.ratio - 1 AS shock, x.open / NULLIF(x.pre_close, 0) - 1 AS gap,
                   x.close / NULLIF(x.open, 0) AS p1,
                   y.ratio AS r2, z.ratio AS r3, z4.ratio AS r4, z5.ratio AS r5
            FROM profiles m
            LEFT JOIN px t ON t.n = m.n AND t.ts_code = m.ts_code
            LEFT JOIN px x ON x.n = m.n + 1 AND x.ts_code = m.ts_code
            LEFT JOIN px y ON y.n = m.n + 2 AND y.ts_code = m.ts_code
            LEFT JOIN px z ON z.n = m.n + 3 AND z.ts_code = m.ts_code
            LEFT JOIN px z4 ON z4.n = m.n + 4 AND z4.ts_code = m.ts_code
            LEFT JOIN px z5 ON z5.n = m.n + 5 AND z5.ts_code = m.ts_code
        )
        SELECT n, board, bucket, ts_code, trend, volatility, log_amount, log_price, returns,
               shock, gap, p1, p1 * r2 AS p2, p1 * r2 * r3 AS p3, p1 * r2 * r3 * r4 * r5 AS p5
        FROM first_leg
        ORDER BY n, board, bucket, ts_code
    """, [str(silver / "stock_daily_basic.parquet"), dates[max(0, first - 1)], dates[last - 1], first, last]).fetchall()


def correlation_matrix(history):
    matrices = []
    for period in (history[:, :30], history[:, 30:]):
        standard = period - period.mean(axis=1, keepdims=True)
        norm = np.linalg.norm(standard, axis=1, keepdims=True)
        has_variation = np.ptp(period, axis=1, keepdims=True) > 0
        unit = np.divide(standard, norm, out=np.full_like(standard, np.nan), where=has_variation & (norm > 0))
        matrices.append(unit @ unit.T)
    return np.minimum(*matrices)


def form_choices(risks, history, shocks):
    # Rows arrive in code order, which is the last tie-break in every ordering.
    differences = np.abs(risks[:, None, :] - risks[None, :, :]) / LIMITS
    eligible = np.all(differences <= 1, axis=2)
    np.fill_diagonal(eligible, False)
    distance = differences.sum(axis=2)
    stable = correlation_matrix(history)
    choices = {}
    for target in np.flatnonzero(shocks <= -0.02):
        donors = np.flatnonzero(eligible[target])
        linked = donors[stable[target, donors] >= 0.30]
        if len(linked) < PEER_COUNT:
            continue
        risk_order = np.lexsort((donors, distance[target, donors]))
        linked_order = np.lexsort((linked, distance[target, linked], -stable[target, linked]))
        r_peers = donors[risk_order[:PEER_COUNT]]
        c_peers = linked[linked_order[:PEER_COUNT]]
        if np.isnan(shocks[np.concatenate((r_peers, c_peers))]).any():
            continue
        choices[target] = (c_peers, r_peers,
                           float(shocks[c_peers].mean() - shocks[target]),
                           float(shocks[r_peers].mean() - shocks[target]))
    return choices, eligible, distance, stable


def lock_pairs(choices, eligible, distance, shocks):
    available = set(choices)
    chosen_peers = {target: set(np.concatenate(record[:2])) for target, record in choices.items()}
    for anchor in choices:
        if anchor not in available:
            continue
        available.remove(anchor)
        matches = []
        for other in available:
            difference = abs(shocks[other] - shocks[anchor])
            if (eligible[anchor, other] and difference <= 0.005 and other not in chosen_peers[anchor]
                    and anchor not in chosen_peers[other]):
                matches.append((distance[anchor, other] + difference / 0.005, other))
        if matches:
            candidate = min(matches)[1]
            available.remove(candidate)
            link = min((anchor, candidate), key=lambda row: (-choices[row][2], row))
            risk = min((anchor, candidate), key=lambda row: (-choices[row][3], row))
            yield anchor, candidate, link, risk


def peer_path(paths, members):
    marked = paths[members, :3]
    common = marked[~np.isnan(marked[:, 2])]
    return common.mean(axis=0) if len(common) >= 8 else None


def marked_target(target, paths, choices, cache):
    if target not in cache:
        cp, rp = (peer_path(paths, refs) for refs in choices[target][:2])
        path = paths[target, :3]
        if cp is None or rp is None or np.isnan(path[2]):
            cache[target] = None
        else:
            cache[target] = (path[2] - 1, int(path.min() <= 0.95), path[2] - cp[2], path[2] - rp[2],
                             *cp, *rp)
    return cache[target]


def record_group(rows, day, metrics, calendar_size):
    n = rows[0][0]
    risk = np.array([row[4:8] for row in rows], dtype=float)
    history = np.array([row[8] for row in rows], dtype=float)
    prices = np.array([row[9:] for row in rows], dtype=float)
    shocks, gaps, paths = prices[:, 0], prices[:, 1], prices[:, 2:]
    choices, eligible, distance, stable = form_choices(risk, history, shocks)
    day["candidates"] += len(choices)
    cache = {}
    for a, b, link, baseline in lock_pairs(choices, eligible, distance, shocks):
        different = bool(link != baseline)
        day["locked"] += 1
        day["locked_disagreement"] += different
        for selected in (a, b):
            c_peers, r_peers = choices[selected][:2]
            metrics["peer_overlap"].append(len(set(c_peers) & set(r_peers)))
            metrics["linked_min_correlation"].extend(stable[selected, c_peers])
            metrics["risk_min_correlation"].extend(stable[selected, r_peers][~np.isnan(stable[selected, r_peers])])
        for label, value in (("gap", gaps), ("y1", paths[:, 0]), ("y5", paths[:, 3])):
            if not np.isnan(value[[a, b]]).any():
                day[f"{label}_pairs"] += 1
                metrics[f"{label}_delta"].append(value[link] - value[baseline])

        values = [marked_target(target, paths, choices, cache) for target in (a, b)]
        if any(value is None for value in values):
            day["not_mature" if n + 3 >= calendar_size else "undefined"] += 1
            continue
        day["joint"] += 1
        day["joint_disagreement"] += different
        targets = dict(zip((a, b), values))
        metrics["delta_y"].append(targets[link][0] - targets[baseline][0])
        metrics["delta_l"].append(targets[link][1] - targets[baseline][1])
        for rule, target in (("link", link), ("risk", baseline)):
            for label, value in zip(LEVEL_FIELDS, targets[target]):
                metrics[f"{rule}_{label}"].append(value)
                if different:
                    metrics[f"discordant_{rule}_{label}"].append(value)
        if not np.isnan(gaps[[a, b]]).any():
            day["cross_pairs"] += 1
            metrics["cross_gap_delta"].append(gaps[link] - gaps[baseline])
            metrics["cross_y_delta"].append(targets[link][0] - targets[baseline][0])


def summarize(days):
    totals = {field: sum(day[field] for day in days) for field in COUNT_FIELDS}
    totals["sessions"] = len(days)
    for key in COUNT_FIELDS[1:]:
        totals[f"{key}_days"] = sum(day[key] > 0 for day in days)
    totals["joint_disagreement_months"] = len({day["date"][:6] for day in days if day["joint_disagreement"]})
    totals["levels"] = {key: average_present(days, key) for key in METRIC_FIELDS}
    return totals


def decide(overall, blocks, inference):
    enough = all(part["joint_disagreement_days"] >= 60 and part["joint_disagreement_months"] >= 12
                 for part in blocks.values())
    gates = None
    interval = inference["ci95"]
    if not enough or interval is None:
        status = "insufficient_identification"
    elif interval[1] <= 0.001:
        status = "economic_increment_insufficient"
    elif interval[0] <= 0.001:
        status = "insufficient_identification"
    else:
        levels, late = overall["levels"], blocks["2022-2023"]["levels"]
        gates = {f"{subset}link_{label}": levels[f"{subset}link_{label}"] > limit
                 for subset in ("", "discordant_") for label, limit in (("y", .003), ("a_c", 0), ("a_r", 0))}
        gates.update(delta_l=levels["delta_l"] <= 0, late_delta_y=late["delta_y"] > 0,
                     late_delta_l=late["delta_l"] <= 0)
        status = "eligible_for_further_attribution" if all(gates.values()) else "point_estimate_gates_failed"
    return {"status": status, "sufficient_disagreement_days_and_months": enough, "point_gates": gates}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--silver", type=Path, default=SILVER)
    parser.add_argument("--days-out", type=Path, default=HERE.parent / "scratch/r56_peer_days.csv")
    parser.add_argument("--summary-out", type=Path, default=HERE / "r56_results.json")
    args = parser.parse_args()
    dates = [date for date in json.loads(CALENDAR.read_text(encoding="utf-8"))["sse_notice_dates"]
             if "20140101" <= date <= "20231231"]
    days = [dict.fromkeys(COUNT_FIELDS, 0) | {"date": date} for date in dates]
    for year, group in groupby(range(len(dates)), key=lambda n: dates[n][:4]):
        indices = list(group)
        with duckdb.connect(config={"threads": 4, "memory_limit": "5GB"}) as db:
            rows = read_batch(db, dates, args.silver, indices[0], indices[-1])
        for day_index, day_rows in groupby(rows, key=lambda row: row[0]):
            metrics = {key: [] for key in METRIC_FIELDS}
            for _, members in groupby(day_rows, key=lambda row: row[1:3]):
                record_group(list(members), days[day_index], metrics, len(dates))
            days[day_index].update({key: mean(values) for key, values in metrics.items() if values})
        print(f"{year} formed and labeled", flush=True)

    overall = summarize(days)
    blocks = {f"{start}-{end}": summarize([day for day in days if start <= int(day["date"][:4]) <= end])
              for start, end in BLOCKS}
    inference = monthly_inference(days)
    result = {"version": "R56 v2", "overall": overall, "blocks": blocks, "monthly_inference": inference,
              "decision": decide(overall, blocks, inference)}
    args.days_out.parent.mkdir(parents=True, exist_ok=True)
    with args.days_out.open("w", encoding="utf-8", newline="") as stream:
        table = csv.DictWriter(stream, fieldnames=["date", *COUNT_FIELDS, *METRIC_FIELDS])
        table.writeheader()
        table.writerows(days)
    args.summary_out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
