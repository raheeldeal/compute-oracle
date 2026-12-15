"""Model vs market on Polymarket GPU contracts that have already settled.

Polymarket's settled Ornn contracts (Oct and Nov 2026) are "end of month" bracket
markets: which price range the Ornn index lands in on the last day of the month.
For every day the market traded, we:
  1. fit the model on Ornn data available before that day (no lookahead),
  2. compute the model's probability for each bracket,
  3. compare with the market's daily price, then score both against the outcome.

Paper P&L uses the paper-trading rules: a flat $100 per signal, entry at the daily
price plus a 1c half-spread plus Polymarket's taker fee, and a 5c minimum edge.
We use the raw model with no spread calibration, because that calibration was
fit on these same months.

    python -m oracle.market_backtest            # data lag 1 day
    python -m oracle.market_backtest --lag 2    # stricter: assume Ornn publishes a day later
"""
from __future__ import annotations

import argparse
import json
import re
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from oracle.http import get_json
from oracle.model import fit, simulate_path
from oracle.paper import FEE_RATE, MIN_EDGE
from oracle.sources import ornn
from oracle.sources.polymarket import GAMMA

ROOT = Path(__file__).resolve().parent.parent
HISTORY = "https://data-api.polymarket.com/v2/prices-history"
GPUS = ["h100", "h200", "b200", "a100"]
MONTHS = ["october", "november"]
HALF_SPREAD = 0.01
STAKE = 100.0
MIN_HISTORY = 20


def parse_bracket(title: str) -> tuple[float, float]:
    """'<$2.25' -> (-inf, 2.25); '$2.25-$2.50' -> (2.25, 2.50); '$3.25+' -> (3.25, inf).
    A value exactly on a boundary goes to the higher bracket, so brackets are [lo, hi)."""
    nums = [float(x) for x in re.findall(r"\$([\d.]+)", title)]
    if title.startswith("<"):
        return -np.inf, nums[0]
    if title.endswith("+"):
        return nums[0], np.inf
    return nums[0], nums[1]


def target_date(desc: str) -> date:
    m = re.search(r"for ([A-Z][a-z]+ \d{1,2}, \d{4})", desc)
    return datetime.strptime(m.group(1), "%B %d, %Y").date()


def daily_prices(token: str) -> dict[date, float]:
    d = get_json(HISTORY, {"token_id": token, "interval": "max", "bucket_seconds": 86400})
    return {datetime.fromtimestamp(r["timestamp"], timezone.utc).date(): float(r["price"])
            for r in d.get("data", [])}


def load_event(gpu: str, month: str) -> dict | None:
    ev = get_json(GAMMA, {"slug": f"gpu-rental-prices-{gpu}-end-of-{month}"})
    if not ev:
        return None
    e = ev[0]
    brackets = []
    for m in e["markets"]:
        lo, hi = parse_bracket(m["groupItemTitle"])
        yes_token = json.loads(m["clobTokenIds"])[0]
        won = json.loads(m["outcomePrices"])[0] == "1"
        brackets.append({"title": m["groupItemTitle"], "lo": lo, "hi": hi, "won": won,
                         "prices": daily_prices(yes_token)})
    return {"slug": e["slug"], "gpu": gpu, "target": target_date(e["description"]), "brackets": brackets}


def run(lag: int = 1, n: int = 4000) -> dict:
    rows = []
    for gpu in GPUS:
        series = ornn.load(ROOT / "data", gpu)
        for month in MONTHS:
            ev = load_event(gpu, month)
            if not ev:
                continue
            realised = dict(series).get(ev["target"].isoformat())
            days = sorted({d for b in ev["brackets"] for d in b["prices"]})
            for D in days:
                if D >= ev["target"]:
                    continue
                cutoff = (D - timedelta(days=lag)).isoformat()
                hist = [x for x in series if x[0] <= cutoff]
                if len(hist) < MIN_HISTORY:
                    continue
                last = date.fromisoformat(hist[-1][0])
                h = (ev["target"] - last).days
                f = fit([v for _, v in hist])
                vals = np.round(simulate_path(f, h, n=n, seed=hash((gpu, month, D)) % 2**32)[:, -1], 2)
                for b in ev["brackets"]:
                    if D not in b["prices"]:
                        continue
                    pm = b["prices"][D]
                    p = float(np.mean((vals >= b["lo"]) & (vals < b["hi"])))
                    p = min(max(p, 0.03), 0.97)
                    rows.append({"gpu": gpu, "month": month, "day": D.isoformat(), "dte": (ev["target"] - D).days,
                                 "bracket": b["title"], "won": b["won"], "model_p": p, "market_p": pm,
                                 "realised": realised})
    return {"rows": rows, "summary": score(rows), "lag": lag}


def score(rows: list[dict]) -> dict:
    if not rows:
        return {}
    y = np.array([r["won"] for r in rows], float)
    pm = np.clip(np.array([r["market_p"] for r in rows]), 0.001, 0.999)
    pmod = np.array([r["model_p"] for r in rows])
    trades = []
    for r in rows:
        ask = min(r["market_p"] + HALF_SPREAD, 0.999)
        no_ask = min(1 - r["market_p"] + HALF_SPREAD, 0.999)
        e_yes = r["model_p"] - ask - FEE_RATE * ask * (1 - ask)
        e_no = (1 - r["model_p"]) - no_ask - FEE_RATE * no_ask * (1 - no_ask)
        side, price, edge = ("YES", ask, e_yes) if e_yes >= e_no else ("NO", no_ask, e_no)
        if edge < MIN_EDGE:
            continue
        shares = STAKE / price
        cost = STAKE + shares * FEE_RATE * price * (1 - price)
        win = r["won"] if side == "YES" else not r["won"]
        trades.append({"gpu": r["gpu"], "month": r["month"], "side": side, "edge": edge,
                       "pnl": (shares if win else 0) - cost, "cost": cost, "win": win})

    def by(key):
        out = {}
        for t in trades:
            k = t[key]
            o = out.setdefault(k, {"trades": 0, "pnl": 0.0, "cost": 0.0})
            o["trades"] += 1
            o["pnl"] += t["pnl"]
            o["cost"] += t["cost"]
        return {k: {"trades": v["trades"], "pnl": round(v["pnl"], 2),
                    "roi": round(v["pnl"] / v["cost"], 3)} for k, v in out.items()}

    pnl = sum(t["pnl"] for t in trades)
    cost = sum(t["cost"] for t in trades)
    return {
        "bracket_days": len(rows),
        "events": sorted({f"{r['gpu']}-{r['month']}" for r in rows}),
        "brier_model": round(float(np.mean((pmod - y) ** 2)), 4),
        "brier_market": round(float(np.mean((pm - y) ** 2)), 4),
        "logloss_model": round(float(-np.mean(y * np.log(pmod) + (1 - y) * np.log(1 - pmod))), 4),
        "logloss_market": round(float(-np.mean(y * np.log(pm) + (1 - y) * np.log(1 - pm))), 4),
        "paper_trades": len(trades),
        "paper_pnl": round(pnl, 2),
        "paper_roi": round(pnl / cost, 3) if cost else None,
        "win_rate": round(float(np.mean([t["win"] for t in trades])), 3) if trades else None,
        "by_gpu": by("gpu"),
        "by_month": by("month"),
        "by_side": by("side"),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lag", type=int, default=1)
    a = ap.parse_args()
    r = run(lag=a.lag)
    out = ROOT / "reports" / f"market_backtest_lag{a.lag}.json"
    out.write_text(json.dumps(r["summary"], indent=2))
    print(json.dumps(r["summary"], indent=2))


if __name__ == "__main__":
    main()
