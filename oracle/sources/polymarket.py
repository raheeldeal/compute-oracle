"""Polymarket GPU rental price markets (tag: gpu-prices), all settled on Ornn OCPI.

Each event is "<GPU> average rental price in <Month> <Year>?" with one binary
market per strike: "Above $X" resolves Yes if the month's mean of finalized
daily OCPI values, rounded to the cent, is above X.
"""
from __future__ import annotations

import csv
import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from oracle.http import get_json

GAMMA = "https://gamma-api.polymarket.com/events"
SLUG_RE = re.compile(r"^(h100|h200|b200|b300|a100)-average-rental-price-in-([a-z]+)-(\d{4})")
MONTHS = {m: i for i, m in enumerate(
    "january february march april may june july august september october november december".split(), 1)}


@dataclass
class Quote:
    ts: str
    event_slug: str
    gpu: str
    month: str  # YYYY-MM
    strike: float
    bid: float | None
    ask: float | None
    last: float | None
    volume: float
    yes_token: str
    no_token: str
    closed: bool
    fees_enabled: bool
    resolved_yes: float | None  # 1.0 / 0.0 once settled, else None


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def fetch_events(closed: bool = False) -> list[dict]:
    out, offset = [], 0
    while True:
        page = get_json(GAMMA, {"tag_slug": "gpu-prices", "closed": str(closed).lower(),
                                "limit": 100, "offset": offset})
        out += page
        if len(page) < 100:
            return out
        offset += 100


def parse(events: list[dict], ts: str | None = None) -> list[Quote]:
    ts = ts or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    quotes = []
    for e in events:
        m = SLUG_RE.match(e["slug"])
        if not m:
            continue
        gpu, mon, yr = m.group(1), m.group(2), m.group(3)
        month = f"{yr}-{MONTHS[mon]:02d}"
        for mk in e.get("markets", []):
            title = mk.get("groupItemTitle") or ""
            sm = re.match(r"Above \$([\d.]+)", title)
            if not sm:
                continue
            tokens = json.loads(mk.get("clobTokenIds") or "[]")
            prices = [_f(p) for p in json.loads(mk.get("outcomePrices") or "[]")]
            closed = bool(mk.get("closed"))
            resolved = None
            if closed and prices and prices[0] in (0.0, 1.0):
                resolved = prices[0]
            quotes.append(Quote(
                ts=ts, event_slug=e["slug"], gpu=gpu, month=month, strike=float(sm.group(1)),
                bid=_f(mk.get("bestBid")), ask=_f(mk.get("bestAsk")),
                last=_f(mk.get("lastTradePrice")), volume=_f(mk.get("volume")) or 0.0,
                yes_token=tokens[0] if tokens else "", no_token=tokens[1] if len(tokens) > 1 else "",
                closed=closed, fees_enabled=bool(mk.get("feesEnabled")), resolved_yes=resolved,
            ))
    return sorted(quotes, key=lambda q: (q.gpu, q.month, q.strike))


def append_snapshot(data_dir: Path, quotes: list[Quote]) -> None:
    """One row per market per run. This is the price history we can backtest against later."""
    p = data_dir / "polymarket" / "quotes.csv"
    p.parent.mkdir(parents=True, exist_ok=True)
    new = not p.exists()
    with p.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(Quote.__dataclass_fields__))
        if new:
            w.writeheader()
        for q in quotes:
            w.writerow(asdict(q))
