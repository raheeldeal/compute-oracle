"""Daily run: collect -> calibrate -> nowcast -> paper trade -> report.

    python -m oracle.cli run          # full pipeline (what CI runs)
    python -m oracle.cli snapshot     # collectors only (what the hourly job runs)
    python -m oracle.cli backtest     # backtest only, prints summary
    python -m oracle.cli site         # build the public index site into _site/
"""
from __future__ import annotations

import argparse
import csv
import json
from datetime import date
from pathlib import Path

import numpy as np

from oracle import backtest, index, leadlag, paper, report
from oracle.model import month_average_samples, prob_above
from oracle.sources import ornn, polymarket, runpod, spheron, vast

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
REPORTS = ROOT / "reports"


def collect() -> dict[str, list]:
    series = {}
    for g in ornn.GPUS:
        try:
            series[g] = ornn.update(DATA, g)
        except Exception as e:  # keep going with stored data
            print(f"ornn {g} fetch failed: {e}")
            series[g] = ornn.load(DATA, g)
    return series


def calibrate(series: dict[str, list]) -> dict:
    cal = {}
    for g, s in series.items():
        if len(s) < backtest.MIN_HISTORY + 20:
            continue
        r = backtest.run(s, n=2000)
        cal[g] = r["summary"]
    (DATA / "calibration.json").write_text(json.dumps(cal, indent=2))
    return cal


def nowcast(series, cal, quotes) -> tuple[dict, dict]:
    probs, dists = {}, {}
    for gpu, month in sorted({(q.gpu, q.month) for q in quotes if not q.closed}):
        s = series.get(gpu)
        if not s or month < s[-1][0][:7]:
            continue
        avg, info = month_average_samples(s, month)
        k = cal.get(gpu, {}).get("spread", 1.0)
        med = float(np.median(avg))
        avg = med + k * (avg - med)
        dists[(gpu, month)] = {**info, "spread": k, "median": round(med, 3),
                               "p05": round(float(np.percentile(avg, 5)), 3),
                               "p95": round(float(np.percentile(avg, 95)), 3)}
        for q in quotes:
            if q.gpu == gpu and q.month == month:
                probs[(q.event_slug, q.strike)] = prob_above(avg, q.strike)
    return probs, dists


def log_forecasts(ts, quotes, probs) -> None:
    """Model probability next to market price for every market, every run.
    Once markets resolve this gives model-vs-market Brier scores."""
    p = DATA / "forecasts.csv"
    new = not p.exists()
    with p.open("a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["ts", "event_slug", "strike", "model_p", "bid", "ask"])
        for q in quotes:
            if (q.event_slug, q.strike) in probs:
                w.writerow([ts, q.event_slug, q.strike, round(probs[(q.event_slug, q.strike)], 4),
                            q.bid, q.ask])


def resolutions_for(trades, quotes) -> dict:
    res = {(q.event_slug, q.strike): q.resolved_yes for q in quotes if q.resolved_yes is not None}
    missing = {t.event_slug for t in trades if t.status == "open"} - {q.event_slug for q in quotes}
    for slug in missing:  # event no longer in the open list: look it up directly
        try:
            ev = polymarket.get_json(polymarket.GAMMA, {"slug": slug})
            for q in polymarket.parse(ev):
                if q.resolved_yes is not None:
                    res[(q.event_slug, q.strike)] = q.resolved_yes
        except Exception as e:
            print(f"settlement lookup failed for {slug}: {e}")
    return res


def snap_vast(ts: str) -> None:
    try:
        vast.append(DATA, [vast.snapshot(g, ts) for g in vast.GPU_NAMES])
    except Exception as e:
        print(f"vast snapshot failed: {e}")
    try:
        runpod.append(DATA, runpod.snapshot(ts))
    except Exception as e:
        print(f"runpod snapshot failed: {e}")
    try:
        spheron.append(DATA, spheron.snapshot(ts))
    except Exception as e:
        print(f"spheron snapshot failed: {e}")


def snapshot() -> None:
    """Hourly: grow the datasets nobody can backfill (quotes, listings, index)."""
    ts = paper.now_ts()
    collect()
    polymarket.append_snapshot(DATA, polymarket.parse(polymarket.fetch_events(closed=False), ts))
    snap_vast(ts)
    print(f"snapshot {ts} done")


def run() -> None:
    ts = paper.now_ts()
    today = date.fromisoformat(ts[:10])
    series = collect()
    cal = calibrate(series)
    tradeable = {g for g, c in cal.items() if c.get("cover90_calibrated", 0) >= paper.MIN_COVER90}

    quotes = polymarket.parse(polymarket.fetch_events(closed=False), ts)
    polymarket.append_snapshot(DATA, quotes)

    snap_vast(ts)

    probs, dists = nowcast(series, cal, quotes)
    log_forecasts(ts, quotes, probs)

    trades = paper.load(DATA)
    settled = paper.settle(trades, resolutions_for(trades, quotes))
    new, signals = paper.decide(quotes, probs, tradeable, trades, today, ts)
    trades += new
    paper.save(DATA, trades)
    book = paper.mark_to_market(trades, quotes)

    md = report.render(ts, series, cal, tradeable, dists, signals, new, trades, book, settled)
    md += "\n" + "\n".join(leadlag.render(leadlag.analyse(DATA)))
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "daily").mkdir(exist_ok=True)
    (REPORTS / "latest.md").write_text(md)
    (REPORTS / "daily" / f"{ts[:10]}.md").write_text(md)
    print(md)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "snapshot", "backtest", "site"])
    a = ap.parse_args()
    if a.cmd == "run":
        run()
    elif a.cmd == "snapshot":
        snapshot()
    elif a.cmd == "site":
        d = index.write_site(ROOT, ROOT / "_site")
        for g, v in d["gpus"].items():
            print(f"{g}: OGI {v['index']} floor {v['floor']} venues {len(v['venues'])}")
    else:
        print(json.dumps(calibrate(collect()), indent=2))


if __name__ == "__main__":
    main()
